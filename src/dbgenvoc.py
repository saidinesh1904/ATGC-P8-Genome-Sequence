"""Conditional, unexecuted dbGENVOC external evaluation from the notebook."""
from functools import partial
from collections import Counter
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .preprocessing import REQ, patient_key, make_bags
from .dataset import spectrum_matrix
from .evaluate import load_model as load_checkpoint
from .inference import predict_many
from .utils import finish as save_figure, display


def evaluate_external(state):
    DATA,OUT,BAGS,FA,lab,ids,CLASSES = state.DATA,state.OUT,state.BAGS,state.FA,state.lab,state.ids,state.CLASSES
    N_FOLDS,RUN_EXTERNAL = state.N_FOLDS,state.RUN_EXTERNAL
    load_model=partial(load_checkpoint,state)
    finish=partial(save_figure,state)
    DB=DATA/'dbgenvoc_variants.tsv'; DB_META=DATA/'dbgenvoc_manifest.json'; DB_RENAME={}
    pd.DataFrame(columns=REQ+['variant_origin','cohort','sequencing']).to_csv(OUT/'dbgenvoc_required_columns.tsv',sep='\t',index=False)
    if not RUN_EXTERNAL or not DB.exists() or not DB_META.exists():
        print('dbGENVOC NOT RUN: export real patient-level somatic variants from assigned portal and supply manifest.')
        (OUT/'dbgenvoc_status.txt').write_text('Not run: missing patient-level export and/or provenance manifest.')
    else:
        dm=json.loads(DB_META.read_text()); assert dm.get('assembly')=='GRCh37' and dm.get('coordinate_system')=='MAF_1_BASED' and dm.get('patient_level') is True and dm.get('release') and dm.get('source_url')
        required=set(REQ+['variant_origin','cohort','sequencing']); d=pd.read_csv(DB,sep='\t',dtype=str).rename(columns=DB_RENAME); assert required<=set(d), required-set(d)
        for col in ['variant_origin','cohort','sequencing']: d[col]=d[col].str.strip().str.upper()
        assert set(d.variant_origin.dropna())<={'SOMATIC','GERMLINE'}, 'Verify somatic/germline mapping'
        assert set(d.cohort.dropna())<={'INDIA','TCGA','LITERATURE'}; assert set(d.sequencing.dropna())<={'WES','WGS','TARGETED'}
        d=d.dropna(subset=['Tumor_Sample_Barcode','variant_origin','cohort','sequencing']); d=d[d.variant_origin=='SOMATIC'].copy(); d['patient_id']=d.Tumor_Sample_Barcode.map(patient_key)
        assert d.groupby('patient_id').cohort.nunique().max()==1 and d.groupby('patient_id').sequencing.nunique().max()==1,'Resolve ambiguous patient source or assay'
        d['tcga_overlap']=d.patient_id.str.startswith('TCGA-')|d.patient_id.isin(lab.index)
        print('Somatic export rows:',len(d),'overlapping/TCGA rows:',int(d.tcga_overlap.sum()))
        summary=d.groupby(['cohort','sequencing']).agg(variants=('patient_id','size'),patients=('patient_id','nunique')); display(summary); summary.to_csv(OUT/'dbgenvoc_export_summary.csv')
        g=d.drop_duplicates(['cohort','sequencing','patient_id','Hugo_Symbol']).groupby(['cohort','sequencing','Hugo_Symbol']).size().rename('exported_patients').reset_index(); g.to_csv(OUT/'dbgenvoc_gene_counts.csv',index=False); display(g.sort_values('exported_patients',ascending=False).head(20))
        ext=d[(d.cohort=='INDIA')&(d.sequencing=='WES')&~d.tcga_overlap].copy()
        EXT_BAGS,EXT_QC=make_bags((ext.iloc[i:i+150000] for i in range(0,len(ext),150000)),FA)
        pd.Series(EXT_QC).to_csv(OUT/'dbgenvoc_qc.csv'); print('Independent-candidate Indian WES bags:',len(EXT_BAGS),EXT_QC)
        if EXT_BAGS:
            assert not set(EXT_BAGS)&set(BAGS)
            rate=EXT_QC.get('reference_mismatch',0)/(EXT_QC['retained']+EXT_QC.get('reference_mismatch',0)); assert rate<.02,'External reference mismatch: verify coordinates/build'
            hp=[p for p in ids if lab[p]=='HNSC']; xp=sorted(EXT_BAGS)
            a=spectrum_matrix(hp,BAGS); b=spectrum_matrix(xp,EXT_BAGS); a=a/a.sum(1,keepdims=True); b=b/b.sum(1,keepdims=True)
            fig,ax=plt.subplots(figsize=(13,3)); ax.plot(a.mean(0),label='TCGA HNSC'); ax.plot(b.mean(0),label='dbGENVOC Indian WES export'); ax.set_xlabel('SBS96 channel + outgroup'); ax.set_ylabel('Mean per-patient fraction'); ax.legend(); finish("external_spectrum")
            pd.DataFrame({'TCGA_HNSC':a.mean(0),'dbGENVOC_indian_WES':b.mean(0)}).to_csv(OUT/'dbgenvoc_spectrum.csv',index=False)
            def prevalence(pp,bags):
                counts=Counter(g for p in pp for g in set(bags[p]['gene'])); return pd.Series({g:n/len(pp) for g,n in counts.items()})
            gp=pd.concat([prevalence(hp,BAGS).rename('TCGA_HNSC'),prevalence(xp,EXT_BAGS).rename('Indian_WES')],axis=1).fillna(0); gp.to_csv(OUT/'external_gene_prevalence.csv'); gp.loc[gp.max(axis=1).nlargest(20).index].plot.bar(figsize=(12,5)); plt.ylabel('Fraction of exported patients'); finish('external_gene_prevalence')
            if dm.get('complete_patient_bags') is True and dm.get('independent_indian_cohort') is True:
                external_rows=[]
                for name in ['ATGC-seq','Focal-MIL']:
                    preds=[]
                    for k in range(N_FOLDS):
                        model,v,cls=load_model('tumour',name,k); assert cls==CLASSES; preds.append(predict_many(model,xp,v,EXT_BAGS)); del model
                    pp=np.mean(preds,axis=0); ex=pd.DataFrame(pp,columns=['prob_'+c for c in CLASSES]); ex.insert(0,'patient_id',xp); ex['predicted_type']=np.array(CLASSES)[pp.argmax(1)]; ex['model']=name; external_rows.append(ex)
                ex=pd.concat(external_rows,ignore_index=True); ex.to_csv(OUT/'dbgenvoc_exploratory_predictions.csv',index=False)
                display(ex.groupby('model').agg(mean_HNSC_probability=('prob_HNSC','mean'),HNSC_assignment_fraction=('predicted_type',lambda x:x.eq('HNSC').mean())))
                ex.boxplot(column='prob_HNSC',by='model'); plt.suptitle(''); plt.ylabel('HNSC model score'); finish('external_hnsc_score_comparison')
                status='Exploratory independent-candidate Indian WES transfer executed; not specificity or clinical validation.'
            else: status='Descriptive analysis only: full independent patient bags not verified.'
        else: status='Descriptive analysis only: no eligible independent-candidate Indian WES bags.'
        (OUT/'dbgenvoc_status.txt').write_text(status); print(status)
