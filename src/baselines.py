"""Conventional LR/RF/MLP baseline training; reduced notebook protocol."""
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import MaxAbsScaler
from sklearn.metrics import log_loss
from .config import SEED
from .dataset import spectrum_matrix, count_dict, weights
from .evaluate import resume_baseline, record

def run_baselines(state, task, folds, targets, classes, balanced=True):
    BAGS, OUT, MLP_TRIALS = state.BAGS, state.OUT, state.MLP_TRIALS

    import warnings
    import time
    import gc

    from sklearn.exceptions import ConvergenceWarning
    from threadpoolctl import threadpool_limits

    total_start = time.time()

    features = ['ctx', 'pos', 'gene', 'count']

    for k, (tr, va, te) in enumerate(folds):

        print('\n' + '=' * 60, flush=True)

        print(
            f'FOLD {k+1}/{len(folds)}',
            flush=True
        )

        y = np.array([targets[p] for p in tr])

        yv = np.array([targets[p] for p in va])

        w = (
            weights(y, len(classes))[y]
            if balanced
            else np.ones(len(y))
        )

        for feature in features:

            start = time.time()

            print(
                f'\nFold {k+1} | Feature: {feature}',
                flush=True
            )

            # Check previously completed models.
            completed = {
                name: resume_baseline(state, 
                    task,
                    f'{name}-{feature}',
                    k,
                    te,
                    targets,
                    classes
                )
                for name in ['LR', 'RF', 'MLP']
            }

            if all(completed.values()):
                print('Already completed. Skipping.')
                continue



            if feature == 'ctx':

                a = spectrum_matrix(tr, BAGS)
                b = spectrum_matrix(te, BAGS)
                av = spectrum_matrix(va, BAGS)

            elif feature == 'count':

                a, b, av = [
                    np.array([
                        [np.log1p(len(BAGS[p]['pos']))]
                        for p in pp
                    ])
                    for pp in (tr, te, va)
                ]

            else:

                dv = DictVectorizer()

                a = dv.fit_transform([
                    count_dict(p, feature, BAGS)
                    for p in tr
                ])

                b = dv.transform([
                    count_dict(p, feature, BAGS)
                    for p in te
                ])

                av = dv.transform([
                    count_dict(p, feature, BAGS)
                    for p in va
                ])

            # Training-only feature scaling.
            sc = MaxAbsScaler()

            a = sc.fit_transform(a)
            b = sc.transform(b)
            av = sc.transform(av)

            print(
                'Training matrix:', a.shape,
                flush=True
            )



            if not completed['LR']:

                print(
                    'Training Logistic Regression...',
                    flush=True
                )

                model = LogisticRegression(
                    max_iter=500,
                    C=1.0,
                    random_state=SEED
                )

                with threadpool_limits(limits=2):

                    model.fit(
                        a,
                        y,
                        sample_weight=w
                    )

                assert list(model.classes_) == list(
                    range(len(classes))
                )

                record(state, 
                    task,
                    f'LR-{feature}',
                    k,
                    te,
                    targets,
                    model.predict_proba(b),
                    classes
                )

                del model



            if not completed['RF']:

                print(
                    'Training Random Forest (100 trees)...',
                    flush=True
                )

                model = RandomForestClassifier(
                    n_estimators=100,
                    min_samples_split=10,
                    n_jobs=-1,
                    random_state=SEED
                )

                model.fit(
                    a,
                    y,
                    sample_weight=w
                )

                assert list(model.classes_) == list(
                    range(len(classes))
                )

                record(state, 
                    task,
                    f'RF-{feature}',
                    k,
                    te,
                    targets,
                    model.predict_proba(b),
                    classes
                )

                del model



            if not completed['MLP']:

                grid = [
                    ((32,), 1e-4, 0.001, 128),
                    ((64,), 1e-3, 0.001, 128),
                    ((64, 32), 1e-3, 0.003, 128)
                ]

                rng = np.random.default_rng(SEED+k)

                # Preserve every original training patient
                # and add weighted resampling.
                ix = (
                    np.concatenate([
                        np.arange(len(y)),
                        rng.choice(
                            len(y),
                            size=len(y),
                            replace=True,
                            p=w/w.sum()
                        )
                    ])
                    if balanced
                    else np.arange(len(y))
                )

                best_score = np.inf
                best_model = None
                best_converged = None

                trial_grid = grid[:MLP_TRIALS]

                for j, config in enumerate(trial_grid):

                    h, alpha, lr, bs = config

                    trial_start = time.time()

                    print(
                        f'MLP trial {j+1}/{len(trial_grid)}'
                        f' | Hidden layers: {h}',
                        flush=True
                    )

                    m = MLPClassifier(
                        hidden_layer_sizes=h,
                        alpha=alpha,
                        learning_rate_init=lr,
                        batch_size=bs,
                        max_iter=60,
                        tol=1e-3,
                        n_iter_no_change=8,
                        random_state=SEED+k
                    )

                    with warnings.catch_warnings(
                        record=True
                    ) as caught:

                        warnings.simplefilter(
                            'always',
                            ConvergenceWarning
                        )

                        with threadpool_limits(limits=2):

                            m.fit(a[ix], y[ix])

                    converged = not any(
                        issubclass(
                            warning.category,
                            ConvergenceWarning
                        )
                        for warning in caught
                    )

                    assert list(m.classes_) == list(
                        range(len(classes))
                    )

                    score = log_loss(
                        yv,
                        m.predict_proba(av),
                        labels=np.arange(len(classes)),
                        sample_weight=(
                            weights(y, len(classes))[yv]
                            if balanced
                            else None
                        )
                    )

                    print(
                        f'Validation loss: {score:.4f}'
                        f' | Epochs: {m.n_iter_}'
                        f' | Converged: {converged}'
                        f' | Elapsed: '
                        f'{time.time()-trial_start:.1f}s',
                        flush=True
                    )

                    if score < best_score:

                        best_score = score
                        best_model = m
                        best_converged = converged

                assert best_model is not None

                record(state, 
                    task,
                    f'MLP-{feature}',
                    k,
                    te,
                    targets,
                    best_model.predict_proba(b),
                    classes
                )

                pd.DataFrame([{
                    'task': task,
                    'fold': k,
                    'feature': feature,
                    'validation_log_loss': best_score,
                    'converged': best_converged,
                    'iterations': best_model.n_iter_,
                    **{
                        key: str(
                            best_model.get_params()[key]
                        )
                        for key in [
                            'hidden_layer_sizes',
                            'alpha',
                            'learning_rate_init',
                            'batch_size'
                        ]
                    }
                }]).to_csv(
                    OUT / (
                        f'{task}_MLP_{feature}'
                        f'_fold{k}_selection.csv'
                    ),
                    index=False
                )

                del best_model

            del a, b, av

            gc.collect()

            print(
                f'Feature {feature} completed'
                f' | Time: '
                f'{(time.time()-start)/60:.2f} min',
                flush=True
            )

        print(
            f'\nFOLD {k+1} COMPLETED',
            flush=True
        )

    print('\n' + '=' * 60)

    print('ALL BASELINE EXPERIMENTS COMPLETED')

    print(
        'Total elapsed minutes:',
        round((time.time()-total_start)/60, 2)
    )

    print('Results saved to:', OUT)

def train_baselines(state):
    OUT,FOLDS,Y,CLASSES = state.OUT,state.FOLDS,state.Y,state.CLASSES
    MLP_TRIALS = state.MLP_TRIALS

    baseline_protocol = {
        'preliminary': True,
        'mlp_trials': 3,
        'mlp_max_iter': 60,
        'rf_trees': 100,
        'lr_max_iter': 500,
        'folds': len(FOLDS),
        'synthetic_data': False
    }

    (OUT / 'baseline_protocol.json').write_text(
        json.dumps(baseline_protocol, indent=2)
    )

    run_baselines(state, 'tumour', FOLDS, Y, CLASSES)
