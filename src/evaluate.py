"""Fold metrics, out-of-fold predictions, checkpoint loading and evaluation.
The final binary/multiclass metric definition is from the notebook repair cell.
"""
from functools import partial
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
    log_loss, roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, roc_curve, auc, precision_recall_curve, brier_score_loss)
from sklearn.calibration import calibration_curve
from .config import DEVICE, SEED
from .dataset import GeneVocab
from .models import ATGC
from .utils import finish, finish as save_figure, atomic_csv, display

def metrics(y, prob):
    y = np.asarray(y)
    prob = np.asarray(prob)
    pred = prob.argmax(axis=1)
    labels = np.arange(prob.shape[1])

    result = {
        'accuracy': accuracy_score(y, pred),
        'balanced_accuracy': balanced_accuracy_score(y, pred),
        'macro_f1': f1_score(
            y, pred,
            labels=labels,
            average='macro',
            zero_division=0
        ),
        'log_loss': log_loss(y, prob, labels=labels)
    }

    try:
        if prob.shape[1] == 2:
            result['roc_auc'] = roc_auc_score(y, prob[:, 1])
            result['average_precision'] = average_precision_score(
                y, prob[:, 1]
            )
        else:
            result['roc_auc'] = roc_auc_score(
                y, prob,
                labels=labels,
                multi_class='ovr',
                average='macro'
            )
    except ValueError:
        result['roc_auc'] = np.nan

    return result

def init_results(state, load_existing=False):
    """Load prior results only for explicit resume/evaluation; never fabricate predictions."""
    state.RESULTS=[]; state.OOF=[]
    if not load_existing: return
    mp, op = state.OUT/'fold_metrics.csv', state.OUT/'oof_predictions.csv'
    if mp.exists() != op.exists():
        raise FileNotFoundError('Both fold_metrics.csv and oof_predictions.csv are required')
    if mp.exists():
        state.RESULTS=pd.read_csv(mp).to_dict('records')
        q=pd.read_csv(op,dtype={'patient_id':str,'true':str})
        state.OOF=[g.copy() for _,g in q.groupby(['task','model','fold'],sort=False)]

def record(state,task,name,fold,pids,targets,prob,classes):
    y=np.array([targets[p] for p in pids]); prob=np.asarray(prob)
    assert prob.shape==(len(pids),len(classes)) and np.isfinite(prob).all()
    key=(task,name,fold)
    state.RESULTS[:]=[r for r in state.RESULTS if (r['task'],r['model'],r['fold'])!=key]
    state.OOF[:]=[d for d in state.OOF if (d.task.iloc[0],d.model.iloc[0],d.fold.iloc[0])!=key]
    row=dict(task=task,model=name,fold=fold,**metrics(y,prob)); state.RESULTS.append(row)
    df=pd.DataFrame(prob,columns=['prob_'+s for s in classes])
    df.insert(0,'true',[classes[i] for i in y]); df.insert(0,'patient_id',pids)
    df['model']=name; df['fold']=fold; df['task']=task; state.OOF.append(df)
    atomic_csv(pd.DataFrame(state.RESULTS),state.OUT/'fold_metrics.csv')
    atomic_csv(pd.concat(state.OOF,ignore_index=True),state.OUT/'oof_predictions.csv')
    print(task,name,'fold',fold,{k:round(v,4) for k,v in row.items() if isinstance(v,float)})

def resume_baseline(state,task,name,k,te,targets,classes):
    if not state.RESUME: return False
    matching=[d for d in state.OOF if (d.task.iloc[0],d.model.iloc[0],d.fold.iloc[0])==(task,name,k)]
    if len(matching)!=1: return False
    q=matching[0]
    if len(q)!=len(te) or not q.patient_id.is_unique or set(q.patient_id)!=set(te): return False
    q=q.set_index('patient_id').loc[list(te)]
    if list(q.true)!=[classes[targets[p]] for p in te]: return False
    prob=q[['prob_'+c for c in classes]].to_numpy()
    if not np.isfinite(prob).all(): return False
    record(state,task,name,k,te,targets,prob,classes)
    return True

def task_summary(state, task):
    RESULTS, OUT = state.RESULTS, state.OUT
    r = pd.DataFrame(RESULTS)
    r = r[r.task == task]

    cols = [
        c for c in [
            'accuracy', 'balanced_accuracy',
            'macro_f1', 'roc_auc',
            'average_precision', 'log_loss'
        ]
        if c in r and r[c].notna().any()
    ]

    tab = r.groupby('model')[cols].agg(['mean', 'std'])
    display(tab)
    tab.to_csv(OUT / f'{task}_summary.csv')
    return r
def oof_task(state, task, name):
    OOF = state.OOF
    frames = [
        d for d in OOF
        if not d.empty
        and d.task.iloc[0] == task
        and d.model.iloc[0] == name
    ]

    if not frames:
        raise ValueError(f"No predictions for {name}")

    return pd.concat(frames, ignore_index=True)
def plot_confusion(state, name):
    CLASSES, C, OUT = state.CLASSES, state.C, state.OUT
    d = oof_task(state, 'tumour', name)

    pred = np.array(CLASSES)[
        d[['prob_' + c for c in CLASSES]]
        .to_numpy().argmax(1)
    ]

    cm = confusion_matrix(
        d.true, pred,
        labels=CLASSES,
        normalize='true'
    )

    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(cm, vmin=0, vmax=1, cmap='Blues')

    ax.set_xticks(range(C), CLASSES, rotation=90)
    ax.set_yticks(range(C), CLASSES)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title(name)

    fig.colorbar(im)
    finish(state, f'{name}_confusion')

    report = pd.DataFrame(
        classification_report(
            d.true, pred,
            labels=CLASSES,
            output_dict=True,
            zero_division=0
        )
    ).T

    display(report)

    report.to_csv(
        OUT / f'{name}_classification_report.csv'
    )

    if 'HNSC' in CLASSES:
        print(
            'HNSC recall:', report.loc['HNSC', 'recall'],
            'precision:', report.loc['HNSC', 'precision']
        )
def paired_bootstrap(state, a, b, n=2000):
    CLASSES = state.CLASSES

    x = oof_task(state, 'tumour', a).set_index('patient_id')
    y = oof_task(state, 'tumour', b).set_index('patient_id')

    if not x.index.is_unique or not y.index.is_unique:
        raise ValueError("Duplicate patient predictions")

    if set(x.index) != set(y.index):
        raise ValueError("Patient sets do not match")

    y = y.loc[x.index]

    if not (x.true == y.true).all():
        raise ValueError("Ground-truth labels do not match")

    pcols = ['prob_' + c for c in CLASSES]
    truth = x.true.to_numpy()

    pred_a = np.array(CLASSES)[
        x[pcols].to_numpy().argmax(1)
    ]

    pred_b = np.array(CLASSES)[
        y[pcols].to_numpy().argmax(1)
    ]

    z = (
        (pred_a == truth).astype(float)
        - (pred_b == truth).astype(float)
    )

    rng = np.random.default_rng(SEED)

    bs = np.array([
        rng.choice(z, len(z), replace=True).mean()
        for _ in range(n)
    ])

    return {
        'comparison': a + ' minus ' + b,
        'difference': z.mean(),
        'lo': np.quantile(bs, .025),
        'hi': np.quantile(bs, .975),
        'patients': len(z),
        'scope': 'Matched available patients'
    }
def load_model(state, task, name, fold):
    OUT = state.OUT

    ck = torch.load(
        OUT / f'{task}_{name}_fold{fold}.pt',
        map_location='cpu',
        weights_only=True
    )

    v = GeneVocab([])
    v.map = ck['gene_vocab']

    m = ATGC(
        len(v),
        len(ck['classes']),
        ck['concept'],
        ck['pool'],
        ck['d'],
        dropout=ck.get('dropout', .15),
        flank=ck.get('flank', 6)
    ).to(DEVICE)

    m.load_state_dict(ck['state'])
    m.eval()

    return m, v, ck['classes']

_oof_task = oof_task
_plot_confusion = plot_confusion
_paired_bootstrap = paired_bootstrap

def evaluate_summary(state):
    RESULTS, OOF, OUT = state.RESULTS, state.OOF, state.OUT
    CLASSES, C, CLASS_ID = state.CLASSES, state.C, state.CLASS_ID
    finish = partial(save_figure, state)
    oof_task = partial(_oof_task, state)
    plot_confusion = partial(_plot_confusion, state)
    paired_bootstrap = partial(_paired_bootstrap, state)
    r = task_summary(state, 'tumour')

    r.groupby('model').accuracy.mean().sort_values().plot.barh(
        figsize=(8, 5),
        title='Mean held-out accuracy'
    )

    plt.xlabel('Accuracy')

    plt.tight_layout()

    finish('tumour_mean_accuracy')

    AVAILABLE_MODELS = sorted({
        d.model.iloc[0]
        for d in OOF
        if not d.empty and d.task.iloc[0] == 'tumour'
    })

    print("Available models:", AVAILABLE_MODELS)

    if 'ATGC-seq' in AVAILABLE_MODELS:
        plot_confusion('ATGC-seq')

    if 'Focal-MIL' in AVAILABLE_MODELS:
        plot_confusion('Focal-MIL')

    pairs = [
        ('Seq-single', 'Seq-sum'),
        ('ATGC-seq', 'Seq-sum'),
        ('Combined-MIL', 'ATGC-seq'),
        ('Focal-MIL', 'ATGC-seq'),
        ('Focal-MIL', 'Combined-MIL'),
        ('Focal-MIL', 'Seq-sum')
    ]

    matched_ref = state.MATCHED_REFERENCE

    if isinstance(matched_ref, str):
        if matched_ref != 'Focal-MIL':
            pairs.append(('Focal-MIL', matched_ref))

    pairs = list(dict.fromkeys(pairs))

    comparisons = []

    for a, b in pairs:

        if a not in AVAILABLE_MODELS or b not in AVAILABLE_MODELS:
            print(f"Skipping unavailable comparison: {a} vs {b}")
            continue

        try:
            comparisons.append(paired_bootstrap(a, b))
        except ValueError as e:
            print(f"Skipping {a} vs {b}: {e}")

    comparison_df = pd.DataFrame(comparisons)

    display(comparison_df)

    comparison_df.to_csv(
        OUT / 'paired_bootstrap.csv',
        index=False
    )

    print("Results analysis completed.")

def per_class(state):
    RESULTS, OOF, OUT = state.RESULTS, state.OOF, state.OUT
    CLASSES, C, CLASS_ID = state.CLASSES, state.C, state.CLASS_ID
    finish = partial(save_figure, state)
    oof_task = partial(_oof_task, state)
    plot_confusion = partial(_plot_confusion, state)
    paired_bootstrap = partial(_paired_bootstrap, state)
    rows=[]
    for name in sorted({d.model.iloc[0] for d in OOF if d.task.iloc[0]=='tumour'}):
        d=oof_task('tumour',name); pred=np.array(CLASSES)[d[['prob_'+c for c in CLASSES]].to_numpy().argmax(1)]
        rep=classification_report(d.true,pred,labels=CLASSES,output_dict=True,zero_division=0)
        rows.extend(dict(model=name,tumor_type=c,**rep[c]) for c in CLASSES)
    q=pd.DataFrame(rows); q.to_csv(OUT/'per_class_all_models.csv',index=False)
    for metric in ['precision','recall']:
        q[q.model.isin(['LR-ctx','RF-ctx','MLP-ctx','ATGC-seq','ATGC-gene','Combined-MIL','Focal-MIL','ATGC-seq-adaptive'])].pivot(index='tumor_type',columns='model',values=metric).plot.bar(figsize=(17,5)); plt.ylabel(metric); finish('per_class_'+metric)

def comparison_plots(state):
    RESULTS, OOF, OUT = state.RESULTS, state.OOF, state.OUT
    CLASSES, C, CLASS_ID = state.CLASSES, state.C, state.CLASS_ID
    finish = partial(save_figure, state)
    oof_task = partial(_oof_task, state)
    plot_confusion = partial(_plot_confusion, state)
    paired_bootstrap = partial(_paired_bootstrap, state)
    from sklearn.metrics import (
        roc_curve, auc,
        precision_recall_curve,
        average_precision_score
    )

    # Available tumour classification results
    rr = pd.DataFrame(RESULTS)
    rr = rr[rr.task == 'tumour'].copy()

    available_models = sorted({
        d.model.iloc[0]
        for d in OOF
        if not d.empty and d.task.iloc[0] == 'tumour'
    })

    print("Available models:", available_models)

    # 1. Performance comparison plots
    for metric in [
        'accuracy',
        'balanced_accuracy',
        'macro_f1',
        'roc_auc',
        'log_loss'
    ]:
        if metric not in rr.columns:
            continue

        a = (
            rr.groupby('model')[metric]
            .agg(['mean', 'std'])
            .dropna(subset=['mean'])
            .sort_values('mean')
        )

        if a.empty:
            continue

        ax = a['mean'].plot.barh(
            xerr=a['std'].fillna(0),
            figsize=(9, 7),
            title=f'{metric}: fold mean ± SD'
        )

        ax.set_xlabel(metric)
        plt.tight_layout()
        finish(f'compare_{metric}')


    # 2. Select available MIL models
    requested_models = [
        'ATGC-seq',
        'ATGC-gene',
        'Combined-MIL',
        'Gated-MIL',
        'Hybrid-MIL',
        'Stratified-MIL',
        'Focal-MIL',
        'Seq-sum'
    ]

    selected_models = [
        name for name in requested_models
        if name in available_models
    ]

    print("Selected models:", selected_models)

    for name in requested_models:
        if name not in available_models:
            print(f"Skipping unavailable model: {name}")


    # 3. Confusion matrices
    for name in selected_models:
        print(f"\nConfusion matrix: {name}")
        plot_confusion(name)


    # 4. HNSC ROC and Precision-Recall curves
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))

    valid_curves = 0

    for name in selected_models:

        d = oof_task('tumour', name)

        if 'prob_HNSC' not in d.columns:
            continue

        if not d.patient_id.is_unique:
            print(f"Skipping {name}: duplicate patients")
            continue

        yy = d.true.eq('HNSC').astype(int)
        pp = d.prob_HNSC

        if yy.nunique() < 2:
            continue

        # ROC curve
        fpr, tpr, _ = roc_curve(yy, pp)
        roc_auc = auc(fpr, tpr)

        axs[0].plot(
            fpr, tpr,
            label=f'{name} ({roc_auc:.3f})'
        )

        # Precision-Recall curve
        precision, recall, _ = precision_recall_curve(yy, pp)
        ap = average_precision_score(yy, pp)

        axs[1].plot(
            recall, precision,
            label=f'{name} ({ap:.3f})'
        )

        valid_curves += 1

    axs[0].plot([0, 1], [0, 1], '--', color='gray')
    axs[0].set_title('HNSC: ROC Curve')
    axs[0].set_xlabel('False Positive Rate')
    axs[0].set_ylabel('True Positive Rate')

    axs[1].set_title('HNSC: Precision-Recall Curve')
    axs[1].set_xlabel('Recall')
    axs[1].set_ylabel('Precision')

    if valid_curves:
        axs[0].legend(fontsize=8)
        axs[1].legend(fontsize=8)

    plt.tight_layout()
    finish('HNSC_ROC_PR_comparison')

    print("\nSection 5.1 completed successfully.")

def bootstrap_calibration(state):
    RESULTS, OOF, OUT = state.RESULTS, state.OOF, state.OUT
    CLASSES, C, CLASS_ID = state.CLASSES, state.C, state.CLASS_ID
    finish = partial(save_figure, state)
    oof_task = partial(_oof_task, state)
    plot_confusion = partial(_plot_confusion, state)
    paired_bootstrap = partial(_paired_bootstrap, state)
    from sklearn.metrics import (
        brier_score_loss,
        accuracy_score,
        balanced_accuracy_score,
        f1_score
    )
    from sklearn.calibration import calibration_curve

    #identifying available models

    available_models = sorted({
        d.model.iloc[0]
        for d in OOF
        if not d.empty and d.task.iloc[0] == 'tumour'
    })

    print("Available models:", available_models)

    #model comparasions

    bootstrap_pairs = [
        ('Focal-MIL', 'ATGC-seq'),
        ('Focal-MIL', 'ATGC-gene'),
        ('Focal-MIL', 'Combined-MIL'),
        ('Focal-MIL', 'Seq-sum'),
        ('Combined-MIL', 'ATGC-seq'),
        ('Seq-single', 'Seq-sum'),
        ('ATGC-seq', 'Seq-sum')
    ]

    matched_ref = state.MATCHED_REFERENCE

    if isinstance(matched_ref, str):
        bootstrap_pairs.extend([
            ('Focal-MIL', matched_ref),
            (matched_ref, 'ATGC-seq')
        ])

    bootstrap_pairs = list(dict.fromkeys(
        (a, b) for a, b in bootstrap_pairs
        if a != b
    ))

    # Full evaluation patient set from completed ATGC-seq
    reference_oof = oof_task('tumour', 'ATGC-seq')
    expected_patients = set(reference_oof.patient_id)

    assert reference_oof.patient_id.is_unique

    rows = []

    N_BOOT = 200 if state.QUICK else 2000


    #paired stratified patient bootstrap

    for a, b in bootstrap_pairs:

        if a not in available_models or b not in available_models:
            print(f"Skipping unavailable: {a} vs {b}")
            continue

        x = oof_task('tumour', a).set_index('patient_id')
        y = oof_task('tumour', b).set_index('patient_id')

        if not x.index.is_unique or not y.index.is_unique:
            print(f"Skipping duplicate predictions: {a} vs {b}")
            continue

        if (
            set(x.index) != expected_patients
            or set(y.index) != expected_patients
        ):
            print(f"Skipping incomplete patient sets: {a} vs {b}")
            continue

        y = y.loc[x.index]

        if not (x.true == y.true).all():
            print(f"Skipping mismatched labels: {a} vs {b}")
            continue

        print(f"Bootstrap: {a} vs {b}")

        t = np.array([CLASS_ID[z] for z in x.true])

        cols = ['prob_' + z for z in CLASSES]

        pa = x[cols].to_numpy().argmax(1)
        pb = y[cols].to_numpy().argmax(1)

        groups = [
            np.flatnonzero(t == i)
            for i in range(C)
            if np.any(t == i)
        ]

        rng = np.random.default_rng(SEED)

        metrics = [
            ('accuracy', accuracy_score),
            ('balanced_accuracy', balanced_accuracy_score),
            (
                'macro_f1',
                lambda t, p: f1_score(
                    t, p,
                    labels=np.arange(C),
                    average='macro',
                    zero_division=0
                )
            )
        ]

        for name, fn in metrics:

            dif = fn(t, pa) - fn(t, pb)
            bs = []

            for _ in range(N_BOOT):

                ix = np.concatenate([
                    rng.choice(g, len(g), replace=True)
                    for g in groups
                ])

                bs.append(
                    fn(t[ix], pa[ix])
                    - fn(t[ix], pb[ix])
                )

            rows.append({
                'comparison': a + ' minus ' + b,
                'metric': name,
                'scope': 'Matched full reference patient set',
                'difference': dif,
                'lo': np.quantile(bs, .025),
                'hi': np.quantile(bs, .975),
                'patients': len(t)
            })

    #save confidence intervals

    ci_all = pd.DataFrame(
        rows,
        columns=[
            'comparison', 'metric', 'scope',
            'difference', 'lo', 'hi', 'patients'
        ]
    )

    ci_all.to_csv(
        OUT / 'all_metric_bootstrap.csv',
        index=False
    )

    display(ci_all)

    #confidence interval plots

    if not ci_all.empty:

        for metric, q in ci_all.groupby('metric'):

            fig, ax = plt.subplots(
                figsize=(10, max(4, len(q) * .6))
            )

            ax.errorbar(
                q.difference,
                np.arange(len(q)),
                xerr=[
                    np.maximum(0, q.difference - q.lo),
                    np.maximum(0, q.hi - q.difference)
                ],
                fmt='o',
                capsize=4
            )

            ax.set_yticks(
                np.arange(len(q)),
                q.comparison
            )

            ax.axvline(0, ls='--', color='gray')

            ax.set_xlabel('Performance difference')

            ax.set_title(
                metric + ' paired stratified patient bootstrap'
            )

            plt.tight_layout()
            finish('bootstrap_' + metric)

    else:
        print("No valid paired comparisons available.")

    #hsnc calibration

    if 'HNSC' in CLASSES:

        fig, ax = plt.subplots(figsize=(7, 6))

        ax.plot(
            [0, 1], [0, 1],
            '--',
            color='gray',
            label='Perfect calibration'
        )

        calibration_models = [
            'ATGC-seq',
            'ATGC-gene',
            'Combined-MIL',
            'Gated-MIL',
            'Focal-MIL',
            'Seq-sum'
        ]

        calibration_rows = []

        for name in calibration_models:

            if name not in available_models:
                continue

            q = oof_task('tumour', name)

            if 'prob_HNSC' not in q.columns:
                continue

            if not q.patient_id.is_unique:
                continue

            if set(q.patient_id) != expected_patients:
                print(f"Skipping incomplete calibration: {name}")
                continue

            y = q.true.eq('HNSC').astype(int)
            p = q.prob_HNSC

            if y.nunique() < 2:
                continue

            obs, pred = calibration_curve(
                y, p,
                n_bins=10,
                strategy='quantile'
            )

            brier = brier_score_loss(y, p)

            ax.plot(
                pred, obs,
                marker='o',
                label=f'{name} Brier={brier:.3f}'
            )

            calibration_rows.append({
                'model': name,
                'brier_score': brier
            })

        ax.legend(fontsize=8)

        ax.set(
            xlabel='Predicted probability',
            ylabel='Observed fraction',
            title='HNSC held-out calibration'
        )

        plt.tight_layout()
        finish('calibration')

        calibration_df = pd.DataFrame(calibration_rows)

        display(calibration_df)

        calibration_df.to_csv(
            OUT / 'HNSC_calibration.csv',
            index=False
        )

    print("Bootstrap and calibration analysis completed.")
