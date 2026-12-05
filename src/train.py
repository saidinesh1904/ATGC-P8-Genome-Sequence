"""MIL fitting, validation-based sequence choice and resumable fold training."""
import gc, hashlib, json
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import log_loss
from .config import SEED, D, BATCH, LR, DEVICE, seed_all, COMPLETED_SPECS
from .dataset import GeneVocab, tensors, train_indices, packed_forward, weights
from .models import ATGC, SeqEncoder
from .inference import predict_many
from .losses import classification_loss
from .evaluate import record
from .utils import finish

def train_model(state, tr,va,targets,classes,concept,pool,seed,balanced=True,sampling="uniform",objective="weighted",dropout=.15,l1=.001,cap=None,flank=6):
    BAGS,EPOCHS,PATIENCE,TRAIN_CAP = state.BAGS,state.EPOCHS,state.PATIENCE,state.TRAIN_CAP
    seed_all(seed); rng=np.random.default_rng(seed); v=GeneVocab(tr,BAGS)
    model=ATGC(len(v),len(classes),concept,pool,d=128 if flank==20 else D,dropout=dropout,flank=flank).to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=1e-4)
    yt=np.array([targets[p] for p in tr]); w=weights(yt,len(classes)) if balanced and objective!='plain' else np.ones(len(classes)); w=torch.tensor(w,dtype=torch.float32,device=DEVICE)
    best=float('inf'); best_state=None; history=[]; stale=0
    for ep in range(EPOCHS):
        model.train(); order=rng.permutation(tr); losses=[]
        for start in range(0,len(order),BATCH):
            ps=order[start:start+BATCH]; opt.zero_grad(set_to_none=True)
            ii=[train_indices(len(BAGS[p]['pos']),rng,BAGS[p]['ctx'] if sampling=='stratified' else None,TRAIN_CAP if cap is None else cap,.6 if flank==20 else .8) for p in ps]
            logits,a=packed_forward(model,BAGS,ps,ii,v); y=torch.tensor([targets[p] for p in ps],device=DEVICE)
            loss=classification_loss(logits,y,w,objective)
            if model.score is not None: loss=loss+l1*torch.stack([z.mean() for z in a.split([len(ix) for ix in ii])]).mean()
            if flank==20 and model.seq is not None: loss=loss+.01*model.seq.fuse[0].weight.square().sum()
            if not torch.isfinite(loss): raise FloatingPointError('Non-finite loss')
            loss.backward(); losses.append(loss.item())
            nn.utils.clip_grad_norm_(model.parameters(),5); opt.step()
        pv=predict_many(model,va,v,BAGS); yv=np.array([targets[p] for p in va]); lv=log_loss(yv,pv,labels=np.arange(len(classes)),sample_weight=weights(yt,len(classes))[yv] if balanced else None); history.append({'epoch':ep+1,'train_loss':float(np.mean(losses)),'validation_loss':float(lv)})
        print(f'{concept}/{pool} epoch {ep+1}: train {np.mean(losses):.4f} validation {lv:.4f}',flush=True)
        if lv<best-1e-5:
            best=lv; best_state={k:x.detach().cpu().clone() for k,x in model.state_dict().items()}; stale=0
        else: stale+=1
        if stale>=PATIENCE: break
    if best_state is None: raise RuntimeError('No valid checkpoint')
    model.load_state_dict(best_state); return model,v,history
def run_mil(state, task,folds,targets,classes,specs,balanced=True,seed_base=SEED,suffix='',flank=6):
    OUT, RUN_TAG, CACHE = state.OUT,state.RUN_TAG,state.CACHE
    EPOCHS,PATIENCE,TRAIN_CAP = state.EPOCHS,state.PATIENCE,state.TRAIN_CAP
    CONTEXT_CHOICES,RESUME = state.CONTEXT_CHOICES,state.RESUME
    for spec in specs:
        name,concept,pool=spec[:3]; sampling,objective=spec[3:] if len(spec)==5 else ('uniform','weighted'); name+=suffix
        for k,(tr,va,te) in enumerate(folds):
            concept=spec[1]
            if task=='tumour' and spec[0]=='ATGC-seq-adaptive': concept=CONTEXT_CHOICES[k]
            if task=='tumour' and CONTEXT_CHOICES.get(k)=='seqpos' and concept in ('combined','gated'): concept += 'pos'
            path=OUT/f'{task}_{name}_fold{k}.pt'
            options=[(.5,.05,TRAIN_CAP)] if flank==20 else [(.15,.001,TRAIN_CAP)]
            if name.startswith('Tuned-') and task=='tumour': options += [(.30,.0001,TRAIN_CAP),(.10,.01,TRAIN_CAP//2)]
            signature=hashlib.sha256(json.dumps(dict(run_tag=RUN_TAG,training_options=options,tr=list(map(str,tr)),va=list(map(str,va)),te=list(map(str,te)),targets=[int(targets[p]) for p in list(tr)+list(va)+list(te)],classes=list(map(str,classes)),cache=str(CACHE),spec=list(spec),selected_concept=concept,seed=int(seed_base+k),flank=flank,epochs=EPOCHS,patience=PATIENCE,cap=TRAIN_CAP,batch=BATCH,d=D,lr=LR,balanced=balanced),sort_keys=True).encode()).hexdigest()
            if RESUME and path.exists():
                ck=torch.load(path,map_location='cpu',weights_only=True)
                if ck.get('signature')==signature:
                    v=GeneVocab([]); v.map=ck['gene_vocab']; model=ATGC(len(v),len(classes),ck['concept'],ck['pool'],ck['d'],dropout=ck['dropout'],flank=ck['flank']).to(DEVICE); model.load_state_dict(ck['state']); record(state, task,name,k,te,targets,predict_many(model,te,v,state.BAGS),classes); del model,ck
                    print('Resumed completed model:',path); continue
                del ck
            best=None
            for drop,l1,cap in options:
                candidate,vv,hh=train_model(state, tr,va,targets,classes,concept,pool,seed_base+k,balanced,sampling,objective,drop,l1,cap,flank)
                val=min(x['validation_loss'] for x in hh)
                if best is None or val<best[0]: best=(val,candidate,vv,hh,drop,l1,cap)
            _,model,v,hist,drop,l1,cap=best
            del best,candidate,vv,hh
            pred=predict_many(model,te,v,state.BAGS); record(state, task,name,k,te,targets,pred,classes)
            tmp=path.with_suffix('.part'); torch.save({'signature':signature,'state':{k:x.cpu() for k,x in model.state_dict().items()},'gene_vocab':v.map,'classes':list(map(str,classes)),'concept':concept,'pool':pool,'d':128 if flank==20 else D,'flank':flank,'dropout':drop,'l1':l1,'cap':cap,'sampling':sampling,'objective':objective,'seed':seed_base+k,'parameters':sum(x.numel() for x in model.parameters())},tmp)
            pd.DataFrame(hist).to_csv(path.with_suffix('.history.csv'),index=False)
            tmp.replace(path)
            del model; gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()

def context_control(state, specs=None):
    FOLDS,BAGS,C,OUT,QUICK = state.FOLDS,state.BAGS,state.C,state.OUT,state.QUICK
    SPECS = COMPLETED_SPECS if specs is None else specs
    RUN_CONTEXT_CONTROL = True
    from sklearn.model_selection import train_test_split
    p=FOLDS[0][0][0]; b=BAGS[p]; v=GeneVocab(FOLDS[0][0], BAGS); ix=np.arange(min(16,len(b['pos'])))
    for spec in SPECS:
        name,concept,pool=spec[:3]; model=ATGC(len(v),C,concept,pool).to(DEVICE); model.eval()
        with torch.no_grad(): logits,a=model(tensors(b,ix,v)); assert logits.shape==(C,) and torch.isfinite(logits).all(); assert a.shape[0]==len(ix)
        del model
    print('Real-bag forward checks passed for all model variants')
    CONTEXT_CHOICES={}
    context_rows=[]
    if RUN_CONTEXT_CONTROL:
        for fold,(tr,va,te) in enumerate(FOLDS):
            rng=np.random.default_rng(SEED+fold)
            def collect(pp):
                xs=[]; ys=[]
                for p in pp:
                    b=BAGS[p]; ix=np.flatnonzero(b['ctx']<96); ix=rng.choice(ix,min(32,len(ix)),replace=False); xs.extend(b['seq'][ix]); ys.extend(b['ctx'][ix])
                return torch.tensor(np.array(xs),dtype=torch.long),torch.tensor(np.array(ys),dtype=torch.long)
            x,y=collect(tr); xv,yv=collect(va)
            scores={}
            for position in [False,True]:
                seed_all(SEED+fold); enc=SeqEncoder(D,position=position).to(DEVICE); head=nn.Linear(D,96).to(DEVICE); opt=torch.optim.AdamW(list(enc.parameters())+list(head.parameters()),lr=.001)
                for ep in range(3 if QUICK else 15):
                    enc.train(); head.train()
                    for ix in torch.randperm(len(y)).split(512):
                        opt.zero_grad(); loss=nn.functional.cross_entropy(head(enc(x[ix].to(DEVICE))),y[ix].to(DEVICE)); loss.backward(); opt.step()
                    enc.eval(); head.eval()
                    with torch.no_grad(): pred=torch.cat([head(enc(xx.to(DEVICE))).argmax(1).cpu() for xx in xv.split(512)]); acc=(pred==yv).float().mean().item()
                    context_rows.append(dict(fold=fold,epoch=ep+1,encoder='position' if position else 'max',validation_accuracy=acc))
                scores[position]=acc; del enc,head,opt
            CONTEXT_CHOICES[fold]='seqpos' if scores[True]>scores[False] else 'seq'
            del x,y,xv,yv
        q=pd.DataFrame(context_rows); q.to_csv(OUT/'context_recovery_validation.csv',index=False)
        q.groupby(['encoder','epoch']).validation_accuracy.mean().unstack(0).plot(title='SNV context recovery: mean inner-validation accuracy'); finish(state, 'context_recovery')
        print('Fold-specific encoder choices:',CONTEXT_CHOICES)

    state.CONTEXT_CHOICES=CONTEXT_CHOICES
    state.MATCHED_REFERENCE='ATGC-seq-adaptive'
    (OUT/'encoder_choices.json').write_text(json.dumps(CONTEXT_CHOICES,indent=2))
    return CONTEXT_CHOICES

def train_tumour(state, specs=None):
    """Run the saved-run configurations unless explicitly given other specs."""
    specs=COMPLETED_SPECS if specs is None else specs
    if not state.CONTEXT_CHOICES:
        context_control(state,specs)
    run_mil(state,'tumour',state.FOLDS,state.Y,state.CLASSES,specs)

if __name__=='__main__':
    from main import main
    import sys
    main(['train', *sys.argv[1:]])
