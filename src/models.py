"""Strand-aware CNN and the ATGC-style MIL architectures.
Model layers and forward computations are preserved from notebook cell 15.
"""
import numpy as np
import torch
from torch import nn
from .config import D
from .preprocessing import N_POS, N_POS30

class ARU(nn.Module):
    def __init__(self): super().__init__(); self.alpha=nn.Parameter(torch.tensor(0.65))
    def forward(self,x): return .5*(x+torch.sqrt(torch.exp(self.alpha.clamp(-20,10))+x.square()))
class ASU(nn.Module):
    def __init__(self): super().__init__(); self.lo=nn.Parameter(torch.tensor(1.39)); self.hi=nn.Parameter(torch.tensor(1.39))
    def forward(self,x):
        lo=torch.sqrt(torch.exp(self.lo.clamp(-20,10))+x.square())
        hi=torch.sqrt(torch.exp(self.hi.clamp(-20,10))+x.square())
        return ((x+lo)/(lo+hi)).clamp(0,1)
class SeqEncoder(nn.Module):
    def __init__(self,d,position=False,flank=6):
        super().__init__(); self.emb=nn.Embedding(6,8); kernels=8 if flank==20 else 16
        self.conv=nn.ModuleList([nn.Sequential(nn.Conv1d(8,kernels,3,padding=1),ARU() if flank==20 else nn.ReLU(),nn.Identity() if position else nn.AdaptiveMaxPool1d(1)) for _ in range(4)])
        self.fuse=nn.Sequential(nn.Linear(kernels*4*(flank if position else 1),d),nn.ReLU())
    def forward(self,x):
        n=x.shape[0]; q=x.reshape(n*2,4,x.shape[-1]); out=[]
        for i,m in enumerate(self.conv): out.append(m(self.emb(q[:,i]).transpose(1,2)).flatten(1))
        return self.fuse(torch.cat(out,dim=-1)).reshape(n,2,-1).amax(1)
class ATGC(nn.Module):
    def __init__(self,n_gene,n_class,concept='seq',pool='attention',d=D,dropout=.15,flank=6):
        super().__init__(); use_position=concept in ('combinedpos','gatedpos'); concept={'combinedpos':'combined','gatedpos':'gated'}.get(concept,concept); self.flank=flank; self.concept=concept; self.pool=pool; self.n_class=n_class; self.h=1 if n_class==2 or pool not in ('attention','hybrid','dynamic','count') else n_class
        self.seq=SeqEncoder(d,position=concept=='seqpos' or use_position or flank==20,flank=flank) if concept in ('seq','seqpos','combined','gated') else None
        self.pos=nn.Embedding(N_POS30 if concept=='pos30' else N_POS,d) if concept in ('pos','pos30','combined','gated') else None
        self.gene=nn.Embedding(n_gene,d) if concept in ('gene','combined','gated') else None
        self.ctx=nn.Embedding(97,d) if concept=='ctx' else None
        self.gate=nn.Sequential(nn.Linear(3*d,d),nn.Tanh(),nn.Linear(d,3)) if concept=='gated' else None
        self.fuse=nn.Sequential(nn.Linear(d*(3 if concept=='combined' else 1),d),nn.ReLU(),nn.Dropout(dropout))
        self.score=(nn.Linear(d,self.h) if flank==20 else nn.Sequential(nn.Linear(d,32),nn.Tanh(),nn.Linear(32,self.h))) if pool in ('attention','hybrid','single','dynamic','count') else None
        self.att_activation=ASU() if flank==20 else nn.Sigmoid()
        self.dynamic_score=nn.Sequential(nn.Linear(2*d,32),nn.Tanh(),nn.Linear(32,self.h)) if pool=='dynamic' else None
        width=d*self.h+(2*d+1 if pool=='hybrid' else 1 if pool=='count' else 0)
        self.head=(nn.Sequential(nn.Linear(width,256),nn.ReLU(),nn.Dropout(.5),nn.Linear(256,128),nn.ReLU(),nn.Dropout(.5),nn.Linear(128,n_class)) if flank==20 else nn.Sequential(nn.Linear(width,128),nn.ReLU(),nn.Dropout(.3),nn.Linear(128,n_class)))
    def encode(self,b):
        q=[]
        if self.seq is not None: q.append(self.seq(b['seq']))
        if self.pos is not None: q.append(self.pos(b['pos30' if self.concept=='pos30' else 'pos']))
        if self.gene is not None: q.append(self.gene(b['gene']))
        if self.ctx is not None: q.append(self.ctx(b['ctx']))
        if self.gate is not None:
            g=self.gate(torch.cat(q,dim=-1)).softmax(-1)
            return self.fuse((torch.stack(q,dim=1)*g[:,:,None]).sum(1))
        return self.fuse(torch.cat(q,dim=-1))
    def attention(self,h,bag_mean=None):
        if self.score is None: return torch.ones((len(h),1),device=h.device)
        if self.dynamic_score is not None:
            if bag_mean is None:
                a=self.att_activation(self.score(h)); w=a.mean(1,keepdim=True); bag_mean=(w*h).sum(0)/w.sum().clamp_min(1e-8)
            return self.att_activation(self.dynamic_score(torch.cat([h,bag_mean.expand_as(h)],-1)))
        return self.att_activation(self.score(h))
    def aggregate(self,b):
        h=self.encode(b); a=self.attention(h)
        return self.stats(h,a),a
    def stats(self,h,a):
        s=a.T@h
        if self.pool=='hybrid':
            return torch.cat([s,h.sum(0,keepdim=True),h.sum(0,keepdim=True)],0)
        return s
    def classify(self,s,n,burden_n=None):
        burden_n=n if burden_n is None else burden_n
        if self.pool=='mean': s=s/max(n,1)
        if self.pool=='hybrid':
            x=torch.cat([torch.log1p(s[:-1]).flatten(),torch.log1p(s[-1]/max(n,1)),s.new_tensor([np.log1p(burden_n)])])
            return self.head(x)
        if self.pool=='count': return self.head(torch.cat([torch.log1p(s).flatten(),s.new_tensor([np.log1p(burden_n)])]))
        return self.head(torch.log1p(s).flatten())
    def forward(self,b):
        s,a=self.aggregate(b); return self.classify(s,len(a)),a
