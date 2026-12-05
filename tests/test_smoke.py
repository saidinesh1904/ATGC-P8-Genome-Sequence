"""Small synthetic fixtures for code checks only, never project evidence."""
import tempfile
import unittest
from pathlib import Path
import importlib
from collections import Counter

import numpy as np
import pandas as pd
import torch

from src.config import RunState, COMPLETED_SPECS, EXTRA_SPECS, DEVICE
from src.preprocessing import (rc, allele_pair, spectrum, encode_row, make_bags,
                               REQ, B2I)
from src.dataset import GeneVocab, train_indices, make_folds, tensors, packed_forward
from src.models import ATGC
from src.inference import full_predict, predict_many
from src.losses import classification_loss
from src.evaluate import metrics, record, init_results, resume_baseline, load_model
from src.train import run_mil


def fixture_bags():
    rng=np.random.default_rng(9)
    return {f'toy-{i:02d}': {
        'seq': rng.integers(0, 6, (3+i%4,2,4,6), dtype=np.uint8),
        'pos': np.arange(1,4+i%4, dtype=np.int32),
        'ctx': rng.integers(0,97,3+i%4,dtype=np.uint8),
        'gene': np.array(['TEST']*(3+i%4)),
        'pos30': np.arange(1,4+i%4,dtype=np.int32),
    } for i in range(12)}


class TestModules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_import_modules(self):
        for name in ['config','download_data','preprocessing','dataset','models','losses',
                     'baselines','train','inference','evaluate','interpretability','msi',
                     'dbgenvoc','report','utils']:
            self.assertIsNotNone(importlib.import_module('src.'+name))

    def test_sequence_and_context(self):
        self.assertEqual(rc('ATGCCA'), 'TGGCAT')
        a=allele_pair('C','T','ATGCAG','TGACTG')
        self.assertEqual(a.shape,(2,4,6))
        self.assertEqual(a[0,2].tolist(), [B2I['C']]+[B2I['-']]*5)
        self.assertEqual(a[1,0].tolist(), [B2I[b] for b in rc('TGACTG')])
        self.assertEqual(spectrum('C','T','AAAAAA','GGGGGG'),34)
        self.assertEqual(spectrum('G','A','CCCCCC','TTTTTT'),34)
        self.assertEqual(spectrum('C','-','AAAAAA','GGGGGG'),96)
        fa={'chr17':'A'*30+'C'+'G'*30}
        x,reason=encode_row('17',31,31,'C','T',fa)
        self.assertIsNone(reason)
        self.assertEqual(x[0].shape,(2,4,6))
        self.assertEqual(x[1],4801)
        self.assertEqual(encode_row('17',31,31,'G','T',fa)[1],'reference_mismatch')
        self.assertEqual(encode_row('17',31,31,'C','T',fa,flank=20)[0][0].shape,(2,4,20))

    def test_qc_and_merging(self):
        fa={'chr17':'A'*30+'CG'+'T'*30}
        p='TCGA-AB-1234'; bc=p+'-01A'
        rows=[['TEST','17','31','31','C','T',bc],['TEST','17','32','32','G','A',bc],
              ['TEST','17','31','31','C','T',bc],['TEST','17','33','33','T','A',bc]]
        df=pd.DataFrame(rows,columns=REQ)
        df['FILTER']=['PASS','PASS','PASS','REJECT']; df['t_ref_count']=['80']*4; df['t_alt_count']=['20']*4
        bags,qc=make_bags([df],fa,tcga=True,selected_samples={p:bc},coverage={})
        self.assertEqual(qc['retained'],2); self.assertEqual(qc['duplicate'],1)
        self.assertEqual(qc['merged_snv_records'],1)
        self.assertEqual(bags[p]['key'],[('17',31,32,'CG','TA')])
        self.assertEqual(bags[p]['seq'].shape,(1,2,4,6))

    def test_folds_and_sampling(self):
        ids=[f'toy-{i}' for i in range(60)]; y={p:i%3 for i,p in enumerate(ids)}
        folds=make_folds(ids,y,nfold=5)
        self.assertEqual(Counter(p for _,_,te in folds for p in te),Counter(ids))
        for tr,va,te in folds:
            self.assertFalse(set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
        ctx=np.repeat(np.arange(7)*16,10)
        ix=train_indices(len(ctx),np.random.default_rng(42),ctx=ctx,cap=14)
        self.assertEqual(len(set(ix)),14); self.assertEqual(set(ctx[ix]//16),set(range(7)))

    def test_all_architectures_and_inference(self):
        bags=fixture_bags(); ids=list(bags)[:3]; v=GeneVocab(ids,bags)
        self.assertEqual(v.encode(['UNKNOWN']).tolist(),[0])
        for spec in COMPLETED_SPECS+EXTRA_SPECS:
            _,concept,pool=spec[:3]
            model=ATGC(len(v),3,concept,pool).to(DEVICE).eval()
            b=bags[ids[0]]; x=tensors(b,np.arange(len(b['pos'])),v)
            with torch.no_grad(): logits,a=model(x)
            self.assertEqual(tuple(logits.shape),(3,)); self.assertTrue(torch.isfinite(logits).all())
            self.assertEqual(a.shape[0],len(b['pos']))
            prob,att=full_predict(model,b,v,attention=True)
            pred=predict_many(model,ids,v,bags)
            self.assertEqual(pred.shape,(3,3)); self.assertEqual(att.shape[0],len(b['pos']))
            np.testing.assert_allclose(pred[0],prob,atol=1e-6)
            np.testing.assert_allclose(pred.sum(1),np.ones(3),atol=1e-6)
        # MSI 20-base pathway, including adaptive activations.
        b=bags[ids[0]].copy(); b['seq']=np.tile(b['seq'][...,:1],(1,1,1,20))
        for concept,pool in [('seq','attention'),('gated','hybrid')]:
            model=ATGC(len(v),2,concept,pool,d=128,flank=20).to(DEVICE)
            self.assertEqual(full_predict(model,b,v).shape,(2,))

    def test_focal_loss_and_metrics(self):
        logits=torch.tensor([[2.,0.],[0.,2.]],requires_grad=True)
        y=torch.tensor([0,1]); w=torch.ones(2)
        ce=classification_loss(logits,y,w,'weighted')
        focal=classification_loss(logits,y,w,'focal')
        self.assertLess(focal.item(),ce.item()); focal.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        q=metrics(np.array([0,1]),np.array([[.9,.1],[.1,.9]]))
        self.assertEqual(q['accuracy'],1.0); self.assertEqual(q['roc_auc'],1.0)

    def test_training_checkpoint_and_resume(self):
        # Only a one-epoch tiny fixture, in a disposable directory.
        # It creates no archived results and uses no real patient data.
        with tempfile.TemporaryDirectory() as temp:
            state=RunState(DATA=Path(temp)/'data',OUT=Path(temp)/'run',EPOCHS=1,TRAIN_CAP=4)
            state.create_dirs(); state.BAGS=fixture_bags(); ids=list(state.BAGS)
            y={p:i%3 for i,p in enumerate(ids)}; classes=['A','B','C']
            tr,va,te=ids[:6],ids[6:9],ids[9:]; state.CONTEXT_CHOICES={0:'seq'}
            run_mil(state,'tumour',[(tr,va,te)],y,classes,[('Focal-MIL','gated','hybrid','stratified','focal')])
            self.assertEqual(len(state.RESULTS),1)
            self.assertTrue((state.OUT/'tumour_Focal-MIL_fold0.pt').is_file())
            model,v,loaded=load_model(state,'tumour','Focal-MIL',0)
            self.assertEqual(loaded,classes)
            p=predict_many(model,te,v,state.BAGS)
            state.RESUME=True; init_results(state,True)
            np.testing.assert_allclose(state.OOF[0][['prob_'+x for x in classes]],p,atol=1e-6)
            run_mil(state,'tumour',[(tr,va,te)],y,classes,[('Focal-MIL','gated','hybrid','stratified','focal')])
            self.assertEqual(len(state.RESULTS),1)


if __name__=='__main__': unittest.main()
