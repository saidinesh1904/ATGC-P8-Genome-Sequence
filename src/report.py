"""Generate a new run report; the archived report remains unchanged."""
import json, platform
import numpy as np
import pandas as pd
import torch
from .config import DEVICE
from .utils import display


def write_report(state):
    RUN_TAG,QUICK,N_FOLDS,EPOCHS,TRAIN_CAP = state.RUN_TAG,state.QUICK,state.N_FOLDS,state.EPOCHS,state.TRAIN_CAP
    OUT,RESULTS,ids,CLASSES,QC = state.OUT,state.RESULTS,state.ids,state.CLASSES,state.QC
    import platform
    import json

    rr = pd.DataFrame(RESULTS)

    report = {
        'run_tag': RUN_TAG,
        'adaptive_encoder_alias': None,
        'matched_reference': state.MATCHED_REFERENCE,
        'repeated_seed_models': [],
        'validation_encoder_choices': state.CONTEXT_CHOICES,
        'device': str(DEVICE),
        'torch': str(torch.__version__),
        'python': platform.python_version(),
        'numpy': np.__version__,
        'pandas': pd.__version__,
        'quick': QUICK,
        'configured_tumour_folds': N_FOLDS,
        'configured_repeat_seeds': [],
        'synthetic_data': False,
        'tumour_epochs_max': EPOCHS,
        'training_cap': TRAIN_CAP,
        'all_mutations_at_inference': True,
        'cohort_patients': len(ids),
        'classes': CLASSES,
        'qc': QC,
        'coverage_applied': bool(state.coverage),
        'coverage_limitation': (
            None if state.coverage
            else 'Coverage filtering absent; public-MAF approximation only'
        ),
        'mlp_trials': state.MLP_TRIALS,
        'public_maf': True,
        'exact_reproduction': False,
        'msi': (
            (OUT/'msi_status.txt').read_text()
            if (OUT/'msi_status.txt').exists()
            else 'Not run'
        ),
        'dbgenvoc': (
            (OUT/'dbgenvoc_status.txt').read_text()
            if (OUT/'dbgenvoc_status.txt').exists()
            else 'Not run'
        ),
        'completed_experiments': (
            rr.groupby(['task', 'model'])['fold']
            .nunique()
            .reset_index(name='completed_folds')
            .to_dict(orient='records')
            if not rr.empty else []
        ),
        'artifacts': sorted(p.name for p in OUT.iterdir())
    }

    (OUT/'run_report.json').write_text(
        json.dumps(report, indent=2, default=str)
    )

    display(report)

    print('Saved results to', OUT.resolve())
    print('Report generation completed.')
