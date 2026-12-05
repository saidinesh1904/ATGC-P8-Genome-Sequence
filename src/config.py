"""Experiment settings and explicit run state. Importing does not download/train."""
from dataclasses import dataclass, field
from pathlib import Path
import random
import numpy as np
import torch

SEED = 42
D = 64
BATCH = 12
LR = 0.001
INFER_CHUNK = 4096
TRAIN_CAP = 2048
N_FOLDS = 5
MIN_CLASS = 125
PAPER_TYPES = 'BLCA BRCA CESC COAD ESCA GBM HNSC KIRC KIRP LAML LGG LIHC LUAD LUSC OV PAAD PCPG PRAD SARC SKCM STAD TGCT THCA UCEC'.split()
MSI_TYPES = ['COAD', 'READ', 'STAD', 'ESCA', 'UCEC', 'UCS']
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
RUN_TAG = 'review_v7_fast_baselines_modular'

# Only the nine tumour MIL variants with five completed folds in the saved notebook.
COMPLETED_SPECS = [
    ('ATGC-seq', 'seq', 'attention'),
    ('Seq-sum', 'seq', 'sum'),
    ('Seq-mean', 'seq', 'mean'),
    ('ATGC-context', 'ctx', 'attention'),
    ('ATGC-position', 'pos', 'attention'),
    ('ATGC-gene', 'gene', 'attention'),
    ('Combined-MIL', 'combined', 'attention'),
    ('Focal-MIL', 'gated', 'hybrid', 'stratified', 'focal'),
    ('ATGC-seq-adaptive', 'seq', 'attention'),
]
# Optional research configurations, not completed in the saved tumour run.
EXTRA_SPECS = [
    ('Seq-single', 'seq', 'single'), ('ATGC-count', 'seq', 'count'),
    ('ATGC-seq-position', 'seqpos', 'attention'), ('Gated-MIL', 'gated', 'attention'),
    ('Hybrid-MIL', 'gated', 'hybrid'), ('Stratified-MIL', 'gated', 'hybrid', 'stratified', 'weighted'),
    ('PlainCE-MIL', 'gated', 'hybrid', 'stratified', 'plain'),
    ('Dynamic-MIL', 'seq', 'dynamic'), ('ATGC-position-30kb', 'pos30', 'attention'),
    ('Tuned-ATGC-seq', 'seq', 'attention'), ('Tuned-Focal-MIL', 'gated', 'hybrid', 'stratified', 'focal'),
]

def seed_all(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False

@dataclass
class RunState:
    DATA: Path = Path('data')
    OUT: Path = Path('runs/reproduction')
    QUICK: bool = False
    RESUME: bool = False
    STRICT_COVERAGE: bool = False
    RUN_30KB: bool = False
    RUN_EXTERNAL: bool = True
    RUN_REPEAT_ANALYSIS: bool = True
    RUN_TAG: str = RUN_TAG
    EPOCHS: int = 35
    PATIENCE: int = 6
    N_FOLDS: int = N_FOLDS
    TRAIN_CAP: int = TRAIN_CAP
    MIN_CLASS: int = MIN_CLASS
    MLP_TRIALS: int = 3
    BAGS: dict = field(default_factory=dict)
    QC: dict = field(default_factory=dict)
    RESULTS: list = field(default_factory=list)
    OOF: list = field(default_factory=list)
    CONTEXT_CHOICES: dict = field(default_factory=dict)
    MATCHED_REFERENCE: str = 'ATGC-seq-adaptive'
    CLASSES: list = field(default_factory=list)
    CLASS_ID: dict = field(default_factory=dict)
    C: int = 0
    Y: dict = field(default_factory=dict)
    FOLDS: list = field(default_factory=list)
    ids: object = None
    lab: object = None
    cohort: object = None
    FA: object = None
    CACHE: object = None
    coverage: dict = field(default_factory=dict)
    provenance: dict = field(default_factory=dict)
    msi_bags: dict = field(default_factory=dict)
    mf: list = field(default_factory=list)
    my: dict = field(default_factory=dict)

    def __post_init__(self):
        self.DATA = Path(self.DATA)
        self.OUT = Path(self.OUT)
        if self.QUICK:
            self.N_FOLDS = 3
            self.EPOCHS = 4
            self.TRAIN_CAP = 512

    @property
    def MC3(self): return self.DATA/'mc3.v0.2.8.PUBLIC.maf.gz'
    @property
    def CDR(self): return self.DATA/'TCGA-CDR-SupplementalTableS1.xlsx'
    @property
    def FASTA(self): return self.DATA/'hg19.fa'
    @property
    def FIG(self): return self.OUT/'figures'

    def create_dirs(self):
        self.DATA.mkdir(parents=True, exist_ok=True)
        self.OUT.mkdir(parents=True, exist_ok=True)
        self.FIG.mkdir(parents=True, exist_ok=True)
