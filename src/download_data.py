"""Acquire public MC3, CDR and GRCh37 reference with notebook checks."""
import gzip, json, shutil
from pathlib import Path
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from .config import PAPER_TYPES, SEED
from .utils import digest, display

SOURCES={
 'mc3':'https://api.gdc.cancer.gov/data/1c8cfe5f-e52d-41ba-94da-f15ea1337efc',
 'cdr':'https://api.gdc.cancer.gov/data/1b5f413e-a8d1-4d10-92eb-7c4ae739ed81',
 'hg19':'https://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/hg19.fa.gz'}
SESSION=requests.Session(); SESSION.mount('https://',HTTPAdapter(max_retries=Retry(total=4,backoff_factor=2,status_forcelist=[429,500,502,503,504])))
def download(url,path,md5=None):
    path=Path(path)
    if path.exists() and path.stat().st_size and (md5 is None or digest(path,'md5')==md5):
        print('Using cached file:',path); return path
    tmp=path.with_name(path.name+'.part')
    try:
        with SESSION.get(url,stream=True,timeout=(30,300)) as r:
            r.raise_for_status()
            with tmp.open('wb') as f:
                for b in r.iter_content(1024*1024):
                    if b: f.write(b)
        if not tmp.stat().st_size or (md5 and digest(tmp,'md5')!=md5): raise ValueError('Invalid download '+str(path))
        tmp.replace(path)
    finally: tmp.unlink(missing_ok=True)
    return path

def acquire(state):
    DATA, OUT, MC3, CDR, FASTA = state.DATA, state.OUT, state.MC3, state.CDR, state.FASTA
    QUICK = state.QUICK
    state.create_dirs()
    download(SOURCES['mc3'],MC3)
    download(SOURCES['cdr'],CDR,'a4591b2dcee39591f59e5e25a6ce75fa')
    if not FASTA.exists() or not FASTA.stat().st_size:
        gz=download(SOURCES['hg19'],DATA/'hg19.fa.gz'); tmp=FASTA.with_suffix('.part')
        try:
            with gzip.open(gz,'rb') as src,tmp.open('wb') as dst: shutil.copyfileobj(src,dst)
            tmp.replace(FASTA)
        finally: tmp.unlink(missing_ok=True)
    with gzip.open(MC3,'rt') as f: assert f.readline(), 'Empty MAF'
    with FASTA.open() as f: assert f.readline().startswith('>'), 'Invalid FASTA'
    raw_labels=pd.read_excel(CDR,sheet_name='TCGA-CDR',dtype=str)
    raw_labels.columns=raw_labels.columns.str.strip()
    lab=raw_labels[['bcr_patient_barcode','type']].dropna().copy()
    lab.columns=['patient_id','tumor_type']; lab.patient_id=lab.patient_id.str.strip().str.upper().str[:12]; lab.tumor_type=lab.tumor_type.str.strip().str.upper()
    lab=lab[lab.patient_id.str.fullmatch(r'TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}')]
    assert lab.groupby('patient_id').tumor_type.nunique().max()==1
    lab=lab.drop_duplicates('patient_id').set_index('patient_id').tumor_type
    print('CDR:',len(lab),'patients;',lab.nunique(),'types')
    print('Paper cohort candidate counts:'); display(lab[lab.isin(PAPER_TYPES)].value_counts())
    provenance={'sources':SOURCES,'raw_sha256':{str(p):digest(p) for p in [MC3,CDR,FASTA]},'paper_types':PAPER_TYPES,'assembly':'GRCh37/hg19','seed':SEED,'quick':QUICK}
    (OUT/'provenance.json').write_text(json.dumps(provenance,indent=2))
    state.lab=lab
    state.provenance=provenance
    return lab
