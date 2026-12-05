"""Patient folds, training-only vocabulary, sampling and tensor batching."""
from collections import Counter
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold, train_test_split
from .config import SEED, N_FOLDS, DEVICE, TRAIN_CAP

def make_folds(pids,targets,nfold=N_FOLDS,strata=None):
    pids=np.asarray(sorted(pids)); y=np.array([targets[p] for p in pids]); st=y if strata is None else np.array([strata[p] for p in pids])
    folds=[]
    for k,(a,b) in enumerate(StratifiedKFold(nfold,shuffle=True,random_state=SEED).split(pids,st)):
        tr,va=train_test_split(pids[a],test_size=.15,stratify=st[a],random_state=SEED+k)
        te=pids[b]; assert not (set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
        assert set(targets[p] for p in tr)==set(targets[p] for p in te)
        folds.append((tr,va,te))
    assert Counter(p for _,_,te in folds for p in te)==Counter(pids)
    return folds

def create_folds(state):
    ids,Y,OUT=state.ids,state.Y,state.OUT
    FOLDS=make_folds(ids,Y,nfold=state.N_FOLDS)
    pd.DataFrame([(k,p,role) for k,f in enumerate(FOLDS) for role,pp in zip(['train','val','test'],f) for p in pp],columns=['fold','patient_id','role']).to_csv(OUT/'folds.csv',index=False)
    state.FOLDS=FOLDS
    return FOLDS
def spectrum_matrix(pids,bags): return np.stack([np.bincount(bags[p]['ctx'],minlength=97) for p in pids]).astype(np.float32)
def count_dict(p,feature,bags): return dict(Counter(map(str,bags[p][feature])))
def weights(y,c): return len(y)/(c*np.maximum(np.bincount(y,minlength=c),1))
class GeneVocab:
    def __init__(self,pids,bags=None):
        bags = {} if bags is None else bags
        counts=Counter(str(g) for p in pids for g in bags[p]['gene']); self.map={g:i+1 for i,(g,n) in enumerate((x for x in counts.most_common() if x[1]>=2))}
    def encode(self,a): return np.asarray([self.map.get(str(g),0) for g in a],np.int64)
    def __len__(self): return len(self.map)+1
def tensors(b,ix,vocab):
    return {k:torch.as_tensor(b[k][ix],device=DEVICE,dtype=torch.long) for k in ['seq','pos','ctx']+(['pos30'] if 'pos30' in b else [])} | {'gene':torch.as_tensor(vocab.encode(b['gene'][ix]),device=DEVICE)}
def train_indices(n,rng,ctx=None,cap=None,keep_fraction=.8):
    k=max(1,min(TRAIN_CAP if cap is None else cap,int(np.ceil(n*keep_fraction))))
    if k>=n: return np.arange(n)
    if ctx is None: return rng.choice(n,k,replace=False)
    groups=np.minimum(ctx.astype(int)//16,6)
    unique=np.unique(groups)
    chosen=np.array([rng.choice(np.flatnonzero(groups==g)) for g in unique],dtype=int)
    if len(chosen)>k: return rng.choice(chosen,k,replace=False)
    remaining=np.setdiff1d(np.arange(n),chosen)
    return rng.permutation(np.concatenate([chosen,rng.choice(remaining,k-len(chosen),replace=False)]))
def packed_forward(model,bags,ps,indices,vocab):
    lengths=[len(ix) for ix in indices]
    packed={k:torch.as_tensor(np.concatenate([bags[p][k][ix] for p,ix in zip(ps,indices)]),device=DEVICE,dtype=torch.long) for k in ['seq','pos','ctx']+(['pos30'] if 'pos30' in bags[ps[0]] else [])}
    packed['gene']=torch.as_tensor(vocab.encode(np.concatenate([bags[p]['gene'][ix] for p,ix in zip(ps,indices)])),device=DEVICE)
    h=model.encode(packed)
    hs=h.split(lengths); aa=[model.attention(hh) for hh in hs]
    logits=torch.stack([model.classify(model.stats(hh,a),k,len(bags[p]['pos'])) for hh,a,k,p in zip(hs,aa,lengths,ps)])
    return logits,torch.cat(aa)
