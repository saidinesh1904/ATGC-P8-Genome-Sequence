"""MAF QC, specimen selection, mutation encoding and patient bags.
The encoding, merge heuristics and bin offsets follow the source notebook.
"""
import hashlib, json
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from .config import PAPER_TYPES
from .utils import digest, display, finish

FLANK=6; ALLELE=6; BASES='ACGTN-'; B2I={c:i for i,c in enumerate(BASES)}
COMP=str.maketrans('ACGTN-','TGCAN-')
SUBS={('C','A'):0,('C','G'):1,('C','T'):2,('T','A'):3,('T','C'):4,('T','G'):5}
CHR=[str(i) for i in range(1,23)]+['X','Y']; CHRID={c:i for i,c in enumerate(CHR)}
N_POS=len(CHR)*300+1
N_POS30=len(CHR)*10000+1
MSI_TYPES=["COAD","READ","STAD","ESCA","UCEC","UCS"]
EXTRA=["t_ref_count","t_alt_count"]
from bisect import bisect_right
REQ=['Hugo_Symbol','Chromosome','Start_Position','End_Position','Reference_Allele','Tumor_Seq_Allele2','Tumor_Sample_Barcode']

def load_coverage(state):
    DATA = state.DATA
    STRICT_COVERAGE = state.STRICT_COVERAGE
    COVER=DATA/"coverage_intervals.tsv"
    COVER_META=DATA/"coverage_manifest.json"
    coverage={}
    if COVER.exists() and COVER_META.exists():
        cm=json.loads(COVER_META.read_text()); assert cm["assembly"]=="GRCh37" and cm["coordinates"]=="BED0" and cm["source"]
        cv=pd.read_csv(COVER,sep="\t",dtype={"sample_id":str,"chrom":str})
        for (sample,ch),g in cv.groupby(["sample_id","chrom"]):
            merged=[]
            for a,b in sorted(zip(g.start.astype(int),g.end.astype(int))):
                assert 0<=a<b
                if merged and a<=merged[-1][1]: merged[-1][1]=max(b,merged[-1][1])
                else: merged.append([a,b])
            coverage[(sample.upper(),ch.removeprefix("chr"))]=([x[0] for x in merged],[x[1] for x in merged])
        if not coverage: raise ValueError('Coverage file contains no intervals')
    else:
        if STRICT_COVERAGE: raise FileNotFoundError("Supply verified coverage_intervals.tsv and coverage_manifest.json")
        print("PUBLIC-MAF APPROXIMATION: coverage resource absent; no coverage filter applied")
    return coverage
def covered(bc,ch,st,en,ref,coverage):
    if not coverage: return True
    a,b=coverage.get((str(bc).upper()[:16],ch),coverage.get((str(bc).upper()[:15],ch),([],[])))
    lo=st-1 if ref!="-" else st-1; hi=max(st,en)
    j=bisect_right(a,lo)-1
    return j>=0 and b[j]>=hi
def rc(s): return s.translate(COMP)[::-1]
def clean(s): return ''.join(c if c in BASES else 'N' for c in str(s).upper())
def fixed(s,k=6):
    s=clean(s)
    if len(s)>k: s=s[:k//2]+s[-(k-k//2):]
    return s.ljust(k,'-')
def token(s): return [B2I.get(c,4) for c in s]
def allele_pair(ref,alt,left,right):
    a=[left,right,fixed(ref,len(left)),fixed(alt,len(left))]
    b=[rc(right),rc(left),fixed(rc(ref),len(left)),fixed(rc(alt),len(left))]
    return np.array([[token(s) for s in a],[token(s) for s in b]],dtype=np.uint8)
def spectrum(ref,alt,left,right):
    if len(ref)!=1 or len(alt)!=1 or ref not in 'ACGT' or alt not in 'ACGT': return 96
    l,r=left[-1],right[0]
    if ref in 'AG': ref,alt,l,r=rc(ref),rc(alt),rc(r),rc(l)
    if (ref,alt) not in SUBS or l not in 'ACGT' or r not in 'ACGT': return 96
    return SUBS[ref,alt]*16+B2I[l]*4+B2I[r]
def encode_row(ch,start,end,ref,alt,fa,flank=FLANK):
    chrom=str(ch).removeprefix('chr').upper()
    if chrom not in CHRID: return None,'chromosome'
    if not ref or not alt or ref==alt or any(c not in 'ACGT-' for c in ref+alt): return None,'allele'
    if ('-' in ref and ref!='-') or ('-' in alt and alt!='-'): return None,'allele'
    nm='chr'+chrom if 'chr'+chrom in fa else chrom
    if nm not in fa: return None,'chromosome'
    if start<1 or end<start-1: return None,'coordinate'
    lstop=start if ref=='-' else start-1; rstart=start if ref=='-' else end
    if ref!='-' and end-start+1!=len(ref): return None,'coordinate'
    if lstop<flank or rstart+flank>len(fa[nm]): return None,'boundary'
    if ref!='-' and str(fa[nm][start-1:end]).upper()!=ref: return None,'reference_mismatch'
    left=str(fa[nm][lstop-flank:lstop]).upper(); right=str(fa[nm][rstart:rstart+flank]).upper()
    if len(left)!=flank or len(right)!=flank or any(c not in 'ACGT' for c in left+right): return None,'context'
    pos=1+CHRID[chrom]*300+(start-1)//1_000_000
    return (allele_pair(ref,alt,left,right),pos,spectrum(ref,alt,left,right)),None
def patient_key(barcode):
    b=str(barcode).strip().upper()
    return b[:12] if b.startswith('TCGA-') else b
def make_bags(chunks,fa,tcga=False,*,selected_samples=None,coverage=None):
    if tcga and selected_samples is None:
        raise ValueError("TCGA preprocessing requires selected_samples")
    coverage = {} if coverage is None else coverage
    store=defaultdict(list); seen=defaultdict(set); qc=Counter()
    for i,df in enumerate(chunks):
        if not set(REQ)<=set(df): raise ValueError('Missing MAF columns: '+str(set(REQ)-set(df)))
        if 'NCBI_Build' in df:
            builds=set(df.NCBI_Build.dropna().str.strip())
            if builds-{'37','GRCh37','hg19'}: raise ValueError('Unsupported genome assembly: '+str(builds))
        if 'FILTER' in df: df=df[df.FILTER.isin(['PASS','wga','native_wga_mix'])]
        df=df.dropna(subset=[c for c in REQ if c!='Hugo_Symbol']).copy()
        df['Hugo_Symbol']=df.Hugo_Symbol.fillna('UNK')
        for col in EXTRA:
            if col not in df: df[col]=np.nan
        for gene,ch,st,en,ref,alt,bc,nref,nalt in df[REQ+EXTRA].itertuples(index=False,name=None):
            qc['candidate']+=1; p=patient_key(bc)
            if tcga and (p not in selected_samples or str(bc).upper()[:16]!=selected_samples[p]):
                qc['outside_cohort_or_sample_type']+=1; continue
            try: st,en=int(st),int(en)
            except (ValueError,TypeError): qc['coordinate']+=1; continue
            ch=str(ch).removeprefix('chr').upper(); ref=str(ref).upper(); alt=str(alt).upper()
            if tcga and not covered(bc,ch,st,en,ref,coverage):
                qc["outside_coverage"]+=1; continue
            key=(ch,st,en,ref,alt)
            if key in seen[p]: qc['duplicate']+=1; continue
            seen[p].add(key)
            enc,reason=encode_row(ch,st,en,ref,alt,fa)
            if reason: qc[reason]+=1; continue
            seq,pos,ctx=enc
            store[p].append((seq,pos,ctx,str(gene),key,nref,nalt)); qc['retained']+=1
        if (i+1)%5==0: print('Chunks:',i+1,'retained mutations:',qc['retained'])
    bags={}
    for p,rows in store.items():
        if tcga: rows=merge_sbs(rows,fa,qc)
        seq,pos,ctx,gene,keys,_,_=zip(*rows)
        bags[p]={'seq':np.stack(seq),'pos':np.asarray(pos,np.int32),'ctx':np.asarray(ctx,np.uint8),
                 'gene':np.asarray(gene,dtype=str),'key':list(keys)}
    return bags,dict(qc)
def maf_chunks(path):
    return pd.read_csv(path,sep='\t',comment='#',dtype=str,compression='infer',chunksize=150000,
                       usecols=lambda c:c in REQ+EXTRA+['FILTER','NCBI_Build'])
def merge_sbs(rows,fa,qc):
    rows=sorted(rows,key=lambda r:(r[4][0],r[4][1],r[4][2])); out=[]; group=[]
    def flush():
        if len(group)<2: out.extend(group); return
        try: counts=np.asarray([[float(r[5]),float(r[6])] for r in group]); mu=counts.mean(0); vaf=counts[:,1]/counts.sum(1)
        except (ValueError,TypeError): out.extend(group); return
        if not np.isfinite(counts).all() or not np.isfinite(vaf).all(): out.extend(group); return
        diff=np.abs(counts-mu); ok=(diff.max()<5 or (diff/np.maximum(mu,1e-9)).max()<.05 or np.abs(vaf-vaf.mean()).max()<.05)
        if not ok: out.extend(group); return
        ch,st,_,_,_=group[0][4]; en=group[-1][4][2]; ref=''.join(r[4][3] for r in group); alt=''.join(r[4][4] for r in group)
        enc,reason=encode_row(ch,st,en,ref,alt,fa)
        if reason: out.extend(group); return
        out.append((*enc,group[0][3],(ch,st,en,ref,alt),*mu)); qc['merged_snv_records']+=len(group)-1
    for r in rows:
        ch,st,en,ref,alt=r[4]; snv=len(ref)==len(alt)==1 and ref in 'ACGT' and alt in 'ACGT'
        if group and (not snv or group[-1][4][0]!=ch or group[-1][4][2]+1!=st or group[-1][3]!=r[3]): flush(); group=[]
        if snv: group.append(r)
        else: out.append(r)
    if group: flush()
    return out

def prepare(state):
    from pyfaidx import Fasta
    DATA, OUT, MC3, FASTA = state.DATA, state.OUT, state.MC3, state.FASTA
    lab, provenance = state.lab, state.provenance
    RUN_30KB, MIN_CLASS, N_FOLDS = state.RUN_30KB, state.MIN_CLASS, state.N_FOLDS
    COVER = DATA/'coverage_intervals.tsv'
    coverage = load_coverage(state)
    scount=Counter()
    for block in pd.read_csv(MC3,sep='\t',comment='#',dtype=str,chunksize=250000,usecols=lambda x:x in ['Tumor_Sample_Barcode','FILTER']):
        if 'FILTER' in block: block=block[block.FILTER.isin(['PASS','wga','native_wga_mix'])]
        scount.update(block.Tumor_Sample_Barcode.dropna().str.upper().str[:16])
    selected_samples={}; ranks={}
    for bc,nv in scount.items():
        p=patient_key(bc); typ=bc[13:15]
        if p not in lab or lab[p] not in PAPER_TYPES+MSI_TYPES: continue
        if coverage and not any((key,chrom) in coverage for key in [bc,bc[:15]] for chrom in CHR): continue
        if typ not in ['01','03','09'] and not (typ=='06' and lab[p]=='SKCM'): continue
        rank=({'01':0,'03':1,'09':2,'06':3}[typ],-nv,bc)
        if p not in ranks or rank<ranks[p]: ranks[p]=rank; selected_samples[p]=bc
    pd.Series(selected_samples,name='sample').to_csv(OUT/'selected_samples.csv')
    FA=Fasta(str(FASTA),as_raw=True,sequence_always_upper=True)
    cachekey=hashlib.sha256(json.dumps({'source':provenance['raw_sha256'],'version':'p8-v4','types':PAPER_TYPES+MSI_TYPES,'coverage':digest(COVER) if coverage else None},sort_keys=True).encode()).hexdigest()[:16]
    CACHE=DATA/f'atgc_bags_{cachekey}.joblib'
    if CACHE.exists():
        BAGS,QC=joblib.load(CACHE)
    else:
        BAGS,QC=make_bags(maf_chunks(MC3),FA,tcga=True,selected_samples=selected_samples,coverage=coverage)
        tmp=CACHE.with_suffix('.part'); joblib.dump((BAGS,QC),tmp,compress=3); tmp.replace(CACHE)
    print('QC:',QC)
    provenance['coverage_applied']=bool(coverage); provenance['coverage_sha256']=digest(COVER) if coverage else None; provenance['preprocessing_cache']=str(CACHE)
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2))
    assert len(BAGS)>100 and QC.get('retained',0)>0
    if RUN_30KB:
        for b in BAGS.values(): b['pos30']=np.array([1+CHRID[ch]*10000+(st-1)//30000 for ch,st,en,ref,alt in b['key']],dtype=np.int32)
    mismatch=QC.get('reference_mismatch',0)/(QC['retained']+QC.get('reference_mismatch',0))
    assert mismatch<0.02, f'Reference mismatch {mismatch:.2%}; investigate genome build'
    ids=np.array(sorted(p for p in BAGS if lab[p] in PAPER_TYPES)); labels=lab.loc[ids]
    keep=labels.value_counts(); ids=np.array([p for p in ids if keep[lab[p]]>=MIN_CLASS]); labels=lab.loc[ids]
    counts=labels.value_counts(); assert counts.min()>=N_FOLDS*2, 'Insufficient class counts'
    CLASSES=sorted(counts.index); C=len(CLASSES); CLASS_ID={s:i for i,s in enumerate(CLASSES)}
    Y={p:CLASS_ID[lab[p]] for p in ids}
    cohort=pd.DataFrame({'patient_id':ids,'tumor_type':labels.values,'mutation_count':[len(BAGS[p]['pos']) for p in ids]})
    cohort.to_csv(OUT/'cohort.csv',index=False); pd.Series(QC).to_csv(OUT/'preprocessing_qc.csv')
    print('Actual matched patients:',len(ids),'classes:',C,'reference mismatch:',mismatch)
    display(cohort.groupby('tumor_type').mutation_count.agg(['size','median','max']))
    state.BAGS, state.QC, state.FA, state.CACHE = BAGS, QC, FA, CACHE
    state.coverage, state.ids, state.CLASSES, state.C = coverage, ids, CLASSES, C
    state.CLASS_ID, state.Y, state.cohort = CLASS_ID, Y, cohort
    fig,ax=plt.subplots(1,2,figsize=(13,4))
    counts.sort_index().plot.bar(ax=ax[0],title='Retained patients per tumour type')
    ax[1].hist(np.log1p(cohort.mutation_count),bins=40)
    ax[1].set_xlabel('log(1 + mutation count)')
    finish(state, 'cohort')
    return BAGS
