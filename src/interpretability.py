"""Sequence logos, deletion tests, embedding clusters and attention analysis.
These analyses require the real mutation bags and trained model checkpoints.
"""
from collections import Counter
from functools import partial
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from .config import SEED, DEVICE
from .preprocessing import BASES, CHR, N_POS, rc
from .dataset import spectrum_matrix, tensors
from .inference import full_predict
from .evaluate import load_model as load_checkpoint
from .utils import finish as save_figure, display


def biological_exploration(state):
    OUT,cohort,ids,lab,BAGS = state.OUT,state.cohort,state.ids,state.lab,state.BAGS
    finish=partial(save_figure,state)
    order=['C>A','C>G','C>T','T>A','T>C','T>G']
    channels=[f'{a}[{sub}]{b}' for sub in order for a in 'ACGT' for b in 'ACGT']
    fig,ax=plt.subplots(figsize=(13,4)); cohort.boxplot(column='mutation_count',by='tumor_type',ax=ax,showfliers=False); ax.set_yscale('log'); ax.tick_params(axis='x',rotation=90); ax.set_title('Mutation bag sizes by cancer'); fig.suptitle(''); finish('bag_sizes')
    fig,ax=plt.subplots(figsize=(16,4))
    for ct in ['HNSC','LUAD','SKCM','COAD']:
        pp=[p for p in ids if lab[p]==ct]
        if not pp: continue
        mat=spectrum_matrix(pp,BAGS)[:,:96]; valid=mat.sum(1)>0; mat=mat[valid]
        if len(mat): ax.plot((mat/mat.sum(1,keepdims=True)).mean(0),label=ct)
    ax.set_xticks(np.arange(7,96,16),order); ax.set_ylabel('Mean patient-normalized SBS fraction'); ax.legend(); finish('sbs96_by_tumour')
    p0=next((p for p in ids if lab[p]=='HNSC' and np.any(BAGS[p]['ctx']<96)),None)
    if p0 is None: print('No observed HNSC SNV available')
    else:
        j=int(np.flatnonzero(BAGS[p0]['ctx']<96)[0]); b=BAGS[p0]; ch,st,en,ref,alt=b['key'][j]
        left=''.join(BASES[x] for x in b['seq'][j,0,0]); right=''.join(BASES[x] for x in b['seq'][j,0,1]);
        fig,ax=plt.subplots(figsize=(10,2)); ax.axis('off'); ax.text(.02,.86,f'{b["gene"][j]} | chr{ch}:{st} | observed HNSC SNV',transform=ax.transAxes);
        for row,allele in enumerate([ref,alt]):
            for k,base in enumerate(left+allele+right): ax.text(.08+k*.065,.55-row*.30,base,fontsize=17,ha='center',fontfamily='monospace',color='crimson' if k==len(left) else 'black',transform=ax.transAxes)
            ax.text(.01,.55-row*.30,['REF','ALT'][row],fontsize=9,transform=ax.transAxes)
        finish('observed_dna_sequence')

def mutation_interpretation(state):
    import logomaker
    FOLDS,BAGS,lab,OUT = state.FOLDS,state.BAGS,state.lab,state.OUT
    load_model=partial(load_checkpoint,state)
    finish=partial(save_figure,state)
    DELETION_REPEATS=5; FRACTIONS=[.05,.10,.20]; top_rows=[]; deletion=[]; motif=[]; gates=[]
    for name in ['ATGC-seq','Focal-MIL']:
        for k,(_,_,te) in enumerate(FOLDS):
            model,v,cls=load_model('tumour',name,k); h=cls.index('HNSC'); rng=np.random.default_rng(SEED+k)
            for pid in [p for p in te if lab[p]=='HNSC']:
                b=BAGS[pid]; prob,a=full_predict(model,b,v,attention=True); score=a[:,h]; rank=np.argsort(-score); n=len(rank); norm=score/max(score.sum(),1e-12)
                for j in rank[:min(10,n)]:
                    ch,st,en,ref,alt=b['key'][j]; top_rows.append(dict(model=name,patient_id=pid,fold=k,gene=b['gene'][j],chrom=ch,start=st,end=en,ref=ref,alt=alt,attention=float(norm[j]),prob_HNSC=float(prob[h])))
                snv=np.flatnonzero(b['ctx']<96)
                if len(snv):
                    m=max(1,int(np.ceil(.1*len(snv)))); sel=snv[np.argsort(-score[snv])[:m]]; rnd=rng.choice(snv,m,replace=False)
                    for group,indices in [('top',sel),('random',rnd)]:
                        for j in indices:
                            ref=b['key'][j][3]; strand=1 if ref in 'AG' else 0; z=b['seq'][j,strand]; seq=''.join(BASES[x] for x in z[0])+BASES[z[2,0]]+''.join(BASES[x] for x in z[1]); motif.append((name,group,pid,seq))
                if n>1:
                    for frac in FRACTIONS:
                        m=min(n-1,max(1,int(n*frac))); allix=np.arange(n); keep=np.setdiff1d(allix,rank[:m]); top=float(prob[h]-full_predict(model,b,v,keep)[h]); rand=[]
                        for _ in range(DELETION_REPEATS): rand.append(float(prob[h]-full_predict(model,b,v,np.setdiff1d(allix,rng.choice(n,m,replace=False)))[h]))
                        deletion.append(dict(model=name,patient_id=pid,fraction=frac,top_drop=top,random_drop=np.mean(rand),difference=top-np.mean(rand)))
                if model.gate is not None:
                    ix=rank[:min(10,n)]; x=tensors(b,ix,v)
                    with torch.no_grad(): g=model.gate(torch.cat([model.seq(x['seq']),model.pos(x['pos']),model.gene(x['gene'])],-1)).softmax(-1).cpu().numpy()
                    gates.append([pid,*g.mean(0)])
            del model
    T=pd.DataFrame(top_rows); DT=pd.DataFrame(deletion); T.to_csv(OUT/'top_mutations_comparison.csv',index=False); DT.to_csv(OUT/'deletion_comparison.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(12,4))
    for ax,(name,q) in zip(axs,DT.groupby('model')):
        agg=q.groupby('fraction')[['top_drop','random_drop']].mean(); agg.plot(marker='o',ax=ax,title=name); ax.set(xlabel='Fraction of mutations removed',ylabel='Mean HNSC probability decrease'); ax.axhline(0,ls=':')
    finish('attention_deletion_curves')
    md=pd.DataFrame(motif,columns=['model','group','patient','sequence']); md.to_csv(OUT/'motif_contexts.csv',index=False)
    fig,axs=plt.subplots(2,2,figsize=(13,6))
    for ax,((name,group),q) in zip(axs.ravel(),md.groupby(['model','group'])):
        matrices=[]
        for _,r in q.groupby('patient'):
            matrices.append(np.array([[np.mean([s[i]==b for s in r.sequence]) for b in 'ACGT'] for i in range(13)]))
        freq=np.mean(matrices,axis=0); freq=np.maximum(freq,1e-12); freq/=freq.sum(1,keepdims=True); info=2+(freq*np.log2(freq)).sum(1); mat=pd.DataFrame(freq*info[:,None],columns=list('ACGT')); mat.index=np.arange(-6,7)
        logomaker.Logo(mat,ax=ax); ax.set(title=f'{name}: {group} SNVs',ylabel='bits',xlabel='Reference context relative to SNV')
    finish('dna_sequence_logos')
    fig,axs=plt.subplots(1,2,figsize=(13,5))
    for ax,(name,q) in zip(axs,T.groupby('model')):
        q.drop_duplicates(['patient_id','gene']).gene.value_counts().head(15).sort_values().plot.barh(ax=ax,title=name); ax.set_xlabel('Held-out HNSC patients with gene among top 10')
    finish('important_genes')
    fig,axs=plt.subplots(2,1,figsize=(14,6),sharex=True)
    for ax,(name,q) in zip(axs,T.groupby('model')):
        for i,ch in enumerate(CHR):
            z=q[q.chrom.eq(ch)]; ax.scatter(i+z.start/300_000_000,z.attention,s=5,alpha=.5)
        ax.set_ylabel('Within-bag attention share'); ax.set_title(name)
    axs[-1].set_xticks(np.arange(len(CHR))+.4,CHR); finish('chromosome_attention')
    if gates:
        gg=pd.DataFrame(gates,columns=['patient_id','sequence','position','gene']); gg.to_csv(OUT/'gates.csv',index=False); gg.iloc[:,1:].boxplot(); plt.ylabel('Gate weight on top-attention mutations'); finish('fusion_gates')
    for name in ['ATGC-seq','Focal-MIL']:
        model,v,cls=load_model('tumour',name,0); rng=np.random.default_rng(SEED); emb=[]; labs=[]; att=[]; seqs=[]
        for pid in FOLDS[0][2]:
            if lab[pid] not in ['HNSC','LUAD','SKCM','COAD']: continue
            b=BAGS[pid]; ix=rng.choice(len(b['pos']),min(12,len(b['pos'])),replace=False)
            with torch.no_grad(): z=model.encode(tensors(b,ix,v)).cpu().numpy()
            emb.extend(z); labs.extend([lab[pid]]*len(z))
        if len(emb)>2:
            xy=PCA(2,random_state=SEED).fit_transform(np.array(emb)); fig,ax=plt.subplots(figsize=(7,5)); labs=np.array(labs)
            for ct in np.unique(labs): ax.scatter(*xy[labs==ct].T,s=8,alpha=.4,label=ct)
            ax.legend(); ax.set(title=f'{name}: held-out mutation embeddings (fold 0 PCA)',xlabel='PC1',ylabel='PC2'); finish(f'{name}_embedding_pca')
        pid=next(p for p in FOLDS[0][2] if lab[p]=='HNSC'); b=BAGS[pid]; _,a=full_predict(model,b,v,attention=True); ix=np.argsort(-a[:,cls.index('HNSC')])[:20]; fig,ax=plt.subplots(figsize=(12,6)); im=ax.imshow(a[ix],aspect='auto'); ax.set_xticks(range(len(cls)),cls,rotation=90); ax.set_yticks(range(len(ix)),[f'{b["gene"][j]} {b["key"][j][0]}:{b["key"][j][1]}' for j in ix],fontsize=7); fig.colorbar(im); ax.set_title(f'{name}: observed patient multi-head attention'); finish(f'{name}_attention_heatmap'); del model
    q=T[T.gene.eq('TP53')]
    if len(q):
        fig,axs=plt.subplots(2,1,figsize=(10,5),sharex=True)
        for ax,(name,r) in zip(axs,q.groupby('model')):
            freq=r.groupby('start').patient_id.nunique(); ax.vlines(freq.index,0,freq.values); ax.scatter(freq.index,freq.values); ax.set_ylabel('Patients'); ax.set_title(name+' TP53 top-attention variants (genomic coordinate)')
        axs[-1].set_xlabel('GRCh37 genomic position'); finish('tp53_genomic_lollipop')

def cluster_interpretation(state):
    import logomaker
    FOLDS,BAGS,lab,OUT = state.FOLDS,state.BAGS,state.lab,state.OUT
    load_model=partial(load_checkpoint,state)
    finish=partial(save_figure,state)
    from sklearn.cluster import KMeans
    for name in ['ATGC-seq','Focal-MIL']:
        model,v,cls=load_model('tumour',name,0); rng=np.random.default_rng(SEED)
        for ct in ['SKCM','LUAD','COAD']:
            if ct not in cls: continue
            xs=[]; scores=[]; contexts=[]; kinds=[]; refs=[]; alts=[]
            for p in FOLDS[0][2]:
                if lab[p]!=ct: continue
                b=BAGS[p]; ix=np.arange(len(b['ctx'])); ix=rng.choice(ix,min(48,len(ix)),replace=False)
                if not len(ix): continue
                with torch.no_grad(): h=model.encode(tensors(b,ix,v)); a=model.attention(h)[:,cls.index(ct)]; xs.extend(h.cpu().numpy()); scores.extend(a.cpu().numpy())
                for j in ix:
                    ref,alt=b['key'][j][3:]; strand=1 if ref and ref[0] in 'AG' else 0; z=b['seq'][j,strand]; refs.append(rc(ref) if strand else ref); alts.append(rc(alt) if strand else alt); kinds.append('SNV' if len(ref)==len(alt)==1 and ref!='-' and alt!='-' else 'deletion' if alt=='-' else 'insertion' if ref=='-' else 'MNV' if len(ref)==len(alt) else 'complex'); contexts.append(''.join(BASES[i] for i in z[0])+''.join(BASES[i] for i in z[1]))
            if len(xs)<6: continue
            x=np.asarray(xs); a=np.asarray(scores); labels=KMeans(6,n_init=10,random_state=SEED).fit_predict(x); order=sorted(np.unique(labels),key=lambda k:np.median(a[labels==k]),reverse=True)
            ix=np.concatenate([np.flatnonzero(labels==k) for k in order]); fig,ax=plt.subplots(figsize=(10,5)); ax.imshow(x[ix].T,aspect='auto'); ax.set(title=name+' '+ct+' clustered instance features',xlabel='Mutation',ylabel='Feature'); finish(f'{name}_{ct}_clusters')
            fig,ax=plt.subplots(); ax.violinplot([a[labels==k] for k in order],showmedians=True); ax.set(title=name+' '+ct+' attention by cluster',ylabel='Raw sigmoid attention'); finish(f'{name}_{ct}_violins')
            q=pd.DataFrame(dict(cluster=labels,attention=a,kind=kinds,ref=refs,alt=alts,flanks=contexts)); q.to_csv(OUT/f'{name}_{ct}_cluster_variants.csv',index=False)
            for kind,part in q.groupby('kind'):
                groups=list(part.groupby('cluster')); fig,axs=plt.subplots(len(groups),1,figsize=(9,2.4*len(groups)),squeeze=False)
                for ax,(k,r) in zip(axs[:,0],groups):
                    ss=np.array([list(t) for t in r.flanks]); freq=np.stack([(ss==base).mean(0) for base in 'ACGT'],axis=1); info=2+np.sum(freq*np.log2(np.maximum(freq,1e-12)),axis=1); logomaker.Logo(pd.DataFrame(freq*info[:,None],columns=list('ACGT')),ax=ax); ax.axvline(5.5,ls=':'); ax.set_title(f'{kind} cluster {k}: n={len(r)}; common alleles '+str(Counter(zip(r.ref,r.alt)).most_common(2)),fontsize=8)
                finish(f'{name}_{ct}_{kind}_cluster_logos')
        del model

def position_gene_attention(state):
    FOLDS,BAGS,OUT = state.FOLDS,state.BAGS,state.OUT
    load_model=partial(load_checkpoint,state)
    finish=partial(save_figure,state)
    records=[]
    for fold,(_,_,te) in enumerate(FOLDS):
        pm,pv,cls=load_model('tumour','ATGC-position',fold); gm,gv,gcls=load_model('tumour','ATGC-gene',fold); assert cls==gcls
        counts=np.zeros(N_POS,np.int64); gs=np.zeros((N_POS,len(cls)),np.float64)
        for pid in te:
            b=BAGS[pid]; bins=b['pos']; np.add.at(counts,bins,1)
            genes,inv=np.unique(b['gene'],return_inverse=True)
            with torch.no_grad(): ge=gm.fuse(gm.gene(torch.as_tensor(gv.encode(genes),device=DEVICE))); a=gm.attention(ge).cpu().numpy()
            np.add.at(gs,bins,a[inv])
        seen=np.flatnonzero(counts); seen=seen[seen>0]
        with torch.no_grad(): pe=pm.fuse(pm.pos(torch.as_tensor(seen,device=DEVICE))); pa=pm.attention(pe).cpu().numpy()
        ga=gs[seen]/counts[seen,None]
        def zscore(x): return (x-x.mean(0))/np.maximum(x.std(0),1e-8)
        pz=zscore(pa); gz=zscore(ga)
        for j,bin_id in enumerate(seen):
            for head,name in enumerate(cls): records.append((fold,int(bin_id),name,int(counts[bin_id]),float(pz[j,head]),float(gz[j,head])))
        del pm,gm
    pos_df=pd.DataFrame(records,columns=['fold','bin','head','mutations','position_z','gene_z']); pos_df.to_csv(OUT/'position_attention_by_head_fold.csv',index=False)
    if len(pos_df):
        summary=pos_df.groupby('bin').agg(position_z=('position_z','mean'),gene_z=('gene_z','mean')).join(pos_df.drop_duplicates(['fold','bin']).groupby('bin').mutations.sum())
        summary.to_csv(OUT/'position_attention_summary.csv')
        fig,ax=plt.subplots(figsize=(14,4)); ax.scatter(summary.index,summary.position_z,s=5); ax.set_xticks(np.arange(len(CHR))*300+120,CHR); ax.axhline(0,ls='--'); ax.set(xlabel='Chromosome (1 Mb bins)',ylabel='Mean held-out attention z-score'); finish('position_zscores')
        fig,ax=plt.subplots(figsize=(6,5)); ax.scatter(summary.position_z,summary.mutations,s=8,alpha=.5); ax.set_yscale('log'); ax.set(xlabel='Mean position attention z-score',ylabel='Held-out mutations per bin'); finish('position_attention_vs_frequency')
        fig,ax=plt.subplots(figsize=(6,5)); ax.scatter(summary.gene_z,summary.position_z,s=8,alpha=.5); ax.set(xlabel='Mean corresponding gene attention z-score',ylabel='Mean position attention z-score'); finish('gene_vs_position_attention')
