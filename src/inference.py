"""All-mutation inference with chunked aggregation for large bags."""
import numpy as np
import torch
from .config import BATCH, INFER_CHUNK
from .dataset import tensors, packed_forward

@torch.no_grad()
def full_predict(model,b,vocab,indices=None,attention=False):
    model.eval(); ix=np.arange(len(b['pos'])) if indices is None else np.asarray(indices)
    if len(ix)==0: raise ValueError('Empty bag')
    total=None; ats=[]; bag_mean=None
    if model.dynamic_score is not None:
        num=None; den=0.
        for j in range(0,len(ix),INFER_CHUNK):
            h=model.encode(tensors(b,ix[j:j+INFER_CHUNK],vocab)); w=model.att_activation(model.score(h)).mean(1,keepdim=True); part=(w*h).sum(0); num=part if num is None else num+part; den=den+w.sum()
        bag_mean=num/den.clamp_min(1e-8)
    for j in range(0,len(ix),INFER_CHUNK):
        h=model.encode(tensors(b,ix[j:j+INFER_CHUNK],vocab)); a=model.attention(h,bag_mean); s=model.stats(h,a); total=s if total is None else total+s
        if attention: ats.append(a.cpu().numpy())
    prob=model.classify(total,len(ix)).softmax(-1).cpu().numpy()
    return (prob,np.concatenate(ats)) if attention else prob
@torch.no_grad()
def predict_many(model,pids,vocab,bags):
    model.eval(); result=[]; group=[]; total=0
    def flush():
        if group:
            logits,_=packed_forward(model,bags,group,[np.arange(len(bags[p]['pos'])) for p in group],vocab)
            result.extend(logits.softmax(-1).cpu().numpy()); group.clear()
    for p in pids:
        m=len(bags[p]['pos'])
        if m>INFER_CHUNK:
            flush(); total=0; result.append(full_predict(model,bags[p],vocab)); continue
        if len(group)>=BATCH or total+m>INFER_CHUNK:
            flush(); total=0
        group.append(p); total+=m
    flush(); return np.stack(result)
