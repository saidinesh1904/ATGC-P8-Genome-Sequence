"""P8 command-line entry point. Default is read-only archived-results viewing."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def archived_summary():
    report=json.loads((ROOT/'results/saved_outputs/run_report.json').read_text())
    print('Saved notebook results (no training performed):')
    print('Patients:',report['cohort_patients'],'| Cancer types:',len(report['classes']))
    print('Tumour models:',sum(x['task']=='tumour' for x in report['completed_experiments']))
    print('See results/README.md, results/saved_outputs and figures/index.csv.')
    print('MSI: preliminary, two folds. dbGENVOC: not evaluated.')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',nargs='?',default='summary',choices=['summary','download','preprocess','train','evaluate','interpret','msi','external','all'])
    parser.add_argument('--data-dir',type=Path,default=ROOT/'data')
    parser.add_argument('--run-dir',type=Path,default=ROOT/'runs/reproduction')
    parser.add_argument('--resume',action='store_true',help='Resume a compatible run in the specified run directory.')
    parser.add_argument('--quick',action='store_true',help='Three folds and reduced MIL epochs; not the reported protocol.')
    parser.add_argument('--strict-coverage',action='store_true')
    parser.add_argument('--extra-models',action='store_true',help='Include additional research configurations not completed in the archived run.')
    parser.add_argument('--models',nargs='+',help='Train only these named MIL configurations (with train/all).')
    parser.add_argument('--skip-baselines',action='store_true',help='Skip LR/RF/MLP training.')
    args=parser.parse_args(argv)
    if args.stage=='summary':
        archived_summary()
        return
    import matplotlib
    matplotlib.use('Agg')
    import pandas as pd
    from src.config import RunState, COMPLETED_SPECS, EXTRA_SPECS, seed_all
    from src.download_data import acquire
    from src.preprocessing import prepare
    from src.dataset import create_folds
    from src.evaluate import init_results, evaluate_summary, per_class, comparison_plots, bootstrap_calibration
    from src.baselines import train_baselines
    from src.train import train_tumour
    from src.interpretability import biological_exploration, mutation_interpretation, cluster_interpretation, position_gene_attention
    from src.msi import train_msi, evaluate_msi, repeat_analysis
    from src.dbgenvoc import evaluate_external
    from src.report import write_report

    state=RunState(DATA=args.data_dir,OUT=args.run_dir,QUICK=args.quick,RESUME=args.resume,STRICT_COVERAGE=args.strict_coverage,RUN_30KB=args.extra_models)
    specs=COMPLETED_SPECS+(EXTRA_SPECS if args.extra_models else [])
    if args.models:
        names={x[0] for x in specs}
        if set(args.models)-names: parser.error('Unknown or disabled model(s): '+', '.join(sorted(set(args.models)-names)))
        specs=[x for x in specs if x[0] in args.models]
    stage=args.stage
    # A separate run directory prevents accidental changes to the archived evidence.
    if stage in ('train','all') and not args.resume and (state.OUT/'fold_metrics.csv').exists():
        parser.error('Existing training results: use a new --run-dir or explicitly select --resume.')
    state.create_dirs(); seed_all()
    init_results(state,load_existing=args.resume or stage in ('evaluate','interpret','msi','external'))
    choice_file=state.OUT/'encoder_choices.json'
    if choice_file.exists() and (args.resume or stage in ('evaluate','interpret','msi','external')):
        state.CONTEXT_CHOICES={int(k):v for k,v in json.loads(choice_file.read_text()).items()}
    if stage=='evaluate':
        cohort_path=state.OUT/'cohort.csv'
        if not cohort_path.exists() or not any(r['task']=='tumour' for r in state.RESULTS):
            parser.error('Evaluation requires a cohort.csv and completed tumour fold_metrics.csv/oof_predictions.csv. For saved results, use summary.')
        state.cohort=pd.read_csv(cohort_path,dtype={'patient_id':str,'tumor_type':str})
        state.CLASSES=sorted(state.cohort.tumor_type.unique()); state.C=len(state.CLASSES)
        state.CLASS_ID={s:i for i,s in enumerate(state.CLASSES)}
        evaluate_summary(state); per_class(state); comparison_plots(state)
        if any(r['task']=='tumour' and r['model']=='ATGC-seq' for r in state.RESULTS): bootstrap_calibration(state)
        return
    # All other stages require real data, never invented training data.
    if stage=='external' and not all((state.DATA/f).exists() for f in ('dbgenvoc_variants.tsv','dbgenvoc_manifest.json')):
        message='Not run: missing patient-level export and/or provenance manifest.'
        (state.OUT/'dbgenvoc_status.txt').write_text(message); print(message); return
    if stage=='msi' and not all((state.DATA/f).exists() for f in ('msi_labels.tsv','msi_manifest.json')):
        message='Not run: verified msi_labels.tsv and msi_manifest.json required.'
        (state.OUT/'msi_status.txt').write_text(message); print(message); return
    acquire(state)
    if stage=='download': return
    prepare(state); create_folds(state)
    if stage in ('preprocess','all'):
        biological_exploration(state)
        if stage=='preprocess': return
    if stage in ('train','all'):
        if not args.skip_baselines: train_baselines(state)
        if set(state.CONTEXT_CHOICES)!=set(range(len(state.FOLDS))): state.CONTEXT_CHOICES={}
        train_tumour(state,specs)
        evaluate_summary(state); per_class(state); comparison_plots(state)
        if any(r['task']=='tumour' and r['model']=='ATGC-seq' for r in state.RESULTS): bootstrap_calibration(state)
    if stage in ('interpret','all'):
        needed=[(name,k) for name in ['ATGC-seq','Focal-MIL','ATGC-position','ATGC-gene'] for k in range(len(state.FOLDS))]
        missing=[f'tumour_{name}_fold{k}.pt' for name,k in needed if not (state.OUT/f'tumour_{name}_fold{k}.pt').exists()]
        if missing:
            print('Interpretability skipped: missing required checkpoints:',', '.join(missing))
        else:
            mutation_interpretation(state); cluster_interpretation(state); position_gene_attention(state)
    if stage in ('msi','all'):
        if train_msi(state): evaluate_msi(state); repeat_analysis(state)
    if stage in ('external','all'): evaluate_external(state)
    write_report(state)


if __name__=='__main__': main()
