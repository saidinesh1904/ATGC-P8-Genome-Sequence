"""Preliminary MSI experiment (two folds, ten epochs, twenty-base contexts)."""
from functools import partial
import json, time, gzip, shutil
from collections import Counter
from bisect import bisect_right
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, average_precision_score
from .config import MSI_TYPES
from .preprocessing import patient_key, encode_row
from .dataset import make_folds
from .train import run_mil
from .evaluate import task_summary, oof_task as get_oof, load_model as load_checkpoint
from .inference import full_predict
from .utils import finish as save_figure, display, digest


def train_msi(state):
    DATA,OUT,BAGS,lab,FA = state.DATA,state.OUT,state.BAGS,state.lab,state.FA
    N_FOLDS,EPOCHS,RUN_TAG = state.N_FOLDS,state.EPOCHS,state.RUN_TAG
    import time
    from collections import Counter

    MSI_START = time.time()

    RUN_MSI = True

    MSI_EPOCHS = 10
    MSI_PATIENCE = 3
    MSI_EVAL_FOLDS = 2

    MSI_SPECS = [
        ('ATGC-seq', 'seq', 'attention'),
        ('Hybrid-MIL', 'gated', 'hybrid')
    ]

    MSI = DATA / 'msi_labels.tsv'
    MSI_META = DATA / 'msi_manifest.json'

    if not MSI.exists() or not MSI_META.exists():
        message='Not run: verified msi_labels.tsv and msi_manifest.json required.'
        (OUT/'msi_status.txt').write_text(message)
        print(message)
        return False

    meta = json.loads(MSI_META.read_text())

    assert meta.get('independent_pcr') is True
    assert meta.get('release')
    assert meta.get('source_url')

    m = pd.read_csv(
        MSI, sep='\t', dtype=str
    ).dropna(
        subset=['patient_id', 'msi_status', 'source']
    )

    m.patient_id = m.patient_id.map(patient_key)
    m.msi_status = m.msi_status.str.strip().str.upper()

    assert set(m.msi_status) <= {
        'MSS', 'MSI-L', 'MSI-H'
    }

    m['target'] = (m.msi_status == 'MSI-H').astype(int)

    assert (
        m.groupby('patient_id').target.nunique().max() == 1
    ), "Conflicting MSI labels"

    m = m.drop_duplicates('patient_id')

    m = m[
        m.patient_id.isin(BAGS)
        & m.patient_id.map(lab).isin(MSI_TYPES)
    ]

    my = dict(zip(m.patient_id, m.target))
    mids = sorted(my)

    print("MSI patients:", len(mids))
    print("MSI class counts:", Counter(my.values()))

    original_bags = BAGS


    cached_bags = state.msi_bags

    if (
        cached_bags
        and set(cached_bags)==set(mids)
        and all(
            b['seq'].shape[-1] == 20
            for b in cached_bags.values()
        )
    ):

        msi_bags = cached_bags

        print(
            "Reusing existing MSI bags:",
            len(msi_bags)
        )

    else:

        print("Extracting 20-base sequence contexts...")

        msi_bags = {}

        try:

            for count, p in enumerate(mids, 1):

                b = original_bags[p]
                ix = []
                seqs = []

                for j, (ch, st, en, ref, alt) in enumerate(
                    b['key']
                ):

                    enc, reason = encode_row(
                        ch, st, en, ref, alt, FA, flank=20
                    )

                    if reason is None:
                        ix.append(j)
                        seqs.append(enc[0])

                if ix:

                    msi_bags[p] = {
                        key: (
                            [b[key][j] for j in ix]
                            if key == 'key'
                            else b[key][ix]
                        )
                        for key in b
                    }

                    msi_bags[p]['seq'] = np.stack(seqs)

                if count % 100 == 0:
                    print(
                        f"Extracted {count}/{len(mids)} patients"
                    )

        finally:
            pass  # flank is an explicit argument; no shared setting is changed

    my = {
        p: my[p]
        for p in msi_bags
        if p in my
    }

    mids = sorted(my)

    mc = ['MSS_or_MSI-L', 'MSI-H']

    assert min(
        Counter(my.values()).get(i, 0)
        for i in [0, 1]
    ) >= N_FOLDS * 3, "Insufficient MSI patients"

    joint = {
        p: f'{lab[p]}:{my[p]}'
        for p in mids
    }

    joint_counts = Counter(joint.values())

    use_joint = (
        min(joint_counts.values()) >= max(N_FOLDS, 12)
        and int(
            .15 * (
                len(mids) * (N_FOLDS - 1) / N_FOLDS
            )
        ) >= len(joint_counts)
    )

    mf = make_folds(
        mids,
        my,
        nfold=state.N_FOLDS, strata=joint if use_joint else None
    )

    mf = mf[:MSI_EVAL_FOLDS]

    print("MSI patients after extraction:", len(mids))
    print("Class distribution:", Counter(my.values()))
    print("Folds evaluated:", len(mf))
    print("Models:", [s[0] for s in MSI_SPECS])

    pd.DataFrame(
        [
            (k, p, role)
            for k, f in enumerate(mf)
            for role, pp in zip(
                ['train', 'val', 'test'], f
            )
            for p in pp
        ],
        columns=['fold', 'patient_id', 'role']
    ).to_csv(
        OUT / 'msi_folds.csv',
        index=False
    )

    old_epochs = EPOCHS
    old_run_tag = RUN_TAG
    old_patience = state.PATIENCE

    try:

        state.BAGS = msi_bags

        state.EPOCHS = MSI_EPOCHS
        state.PATIENCE = MSI_PATIENCE

        state.RUN_TAG = str(old_run_tag) + '_msi_reduced_v1'

        print("\nStarting MSI training")
        print("Maximum epochs:", state.EPOCHS)
        print("Early stopping patience:", state.PATIENCE)

        run_mil(
            state, 'msi',
            mf,
            my,
            mc,
            MSI_SPECS,
            balanced=False,
            flank=20
        )

        msi_results = task_summary(state, 'msi')

        (OUT / 'msi_status.txt').write_text(
            'Preliminary MSI experiment: '
            f'{MSI_EVAL_FOLDS} of {N_FOLDS} outer folds, '
            f'{MSI_EPOCHS} maximum epochs, '
            'ATGC-seq and Hybrid-MIL, '
            'real publication-study MSI labels. '
            + json.dumps(meta)
        )

    finally:

        state.BAGS = original_bags
        state.EPOCHS = old_epochs
        state.PATIENCE = old_patience
        state.RUN_TAG = old_run_tag

    elapsed = (time.time() - MSI_START) / 60

    print("\nMSI experiment completed.")
    print(f"Total elapsed time: {elapsed:.2f} minutes")
    print("Original training configuration restored.")
    state.msi_bags, state.mf, state.my = msi_bags, mf, my
    return True

def evaluate_msi(state):
    DATA,OUT,RESULTS,lab=state.DATA,state.OUT,state.RESULTS,state.lab
    finish=partial(save_figure,state)
    oof_task=partial(get_oof,state)
    if any(r['task']=='msi' for r in RESULTS):
        names=sorted({r['model'] for r in RESULTS if r['task']=='msi'}); rows=[]; fig,ax=plt.subplots(figsize=(8,6))
        for name in names:
            d=oof_task('msi',name); y=d.true.eq('MSI-H').astype(int); score=d['prob_MSI-H']; precision,recall,_=precision_recall_curve(y,score); ax.plot(recall,precision,label=f'{name} AP={average_precision_score(y,score):.3f}')
            d=d.assign(tumor_type=d.patient_id.map(lab))
            for ct,g in d.groupby('tumor_type'):
                yy=g.true.eq('MSI-H').astype(int); pp=g['prob_MSI-H'].ge(.5).astype(int); tp=int(((yy==1)&(pp==1)).sum()); fp=int(((yy==0)&(pp==1)).sum()); fn=int(((yy==1)&(pp==0)).sum()); rows.append(dict(model=name,tumor_type=ct,n=len(g),positive=int(yy.sum()),precision=tp/(tp+fp) if tp+fp else np.nan,recall=tp/(tp+fn) if tp+fn else np.nan,AP=average_precision_score(yy,g['prob_MSI-H']) if yy.nunique()==2 else np.nan))
        ax.set(xlabel='Recall',ylabel='Precision',title='Held-out PCR MSI precision-recall'); ax.legend(fontsize=7); finish('msi_pr_curves'); pd.DataFrame(rows).to_csv(OUT/'msi_per_cancer.csv',index=False)
        mp=DATA/'mantis_scores.tsv'; mm=DATA/'mantis_manifest.json'
        if mp.exists() and mm.exists():
            meta=json.loads(mm.read_text()); assert meta.get('source_url') and meta.get('release') and meta.get('higher_is_msi') is True
            z=pd.read_csv(mp,sep='\t',dtype={'patient_id':str}); assert z.patient_id.is_unique; z['mantis_score']=pd.to_numeric(z.mantis_score,errors='raise'); assert np.isfinite(z.mantis_score).all()
            d=oof_task('msi','ATGC-seq').merge(z,on='patient_id',validate='one_to_one'); yy=d.true.eq('MSI-H').astype(int)
            if yy.nunique()==2:
                fig,ax=plt.subplots(); rows=[]
                for name,col in [('ATGC','prob_MSI-H'),('MANTIS','mantis_score')]:
                    pr,re,_=precision_recall_curve(yy,d[col]); ap=average_precision_score(yy,d[col]); ax.plot(re,pr,label=f'{name}: {ap:.3f}'); rows.append(dict(model=name,n=len(d),AP=ap))
                ax.legend(); ax.set(xlabel='Recall',ylabel='Precision',title='Matched PCR-labelled patients'); finish('msi_mantis_matched'); pd.DataFrame(rows).to_csv(OUT/'msi_mantis_matched.csv',index=False)
        else: print('MANTIS comparison unavailable: supply verified patient-level score file and manifest.')
    else: print('MSI evaluation unavailable: no verified PCR cohort results.')

def repeat_analysis(state):
    DATA,OUT,RESULTS=state.DATA,state.OUT,state.RESULTS
    RUN_REPEAT_ANALYSIS=state.RUN_REPEAT_ANALYSIS
    mf,msi_bags,my=state.mf,state.msi_bags,state.my
    load_model=partial(load_checkpoint,state)
    finish=partial(save_figure,state)
    import requests
    import gzip
    import shutil
    from bisect import bisect_right

    if RUN_REPEAT_ANALYSIS and any(
        r['task'] == 'msi' for r in RESULTS
    ):

        repfile = DATA / 'hg19_simpleRepeat.txt.gz'
        existing_file = DATA / 'simpleRepeat.txt.gz'

        if not repfile.exists() and existing_file.exists():
            shutil.copy2(existing_file, repfile)

        if not repfile.exists():

            urls = [
                'https://hgdownload.soe.ucsc.edu/goldenPath/hg19/database/simpleRepeat.txt.gz',
                'https://hgdownload.cse.ucsc.edu/goldenPath/hg19/database/simpleRepeat.txt.gz',
                'https://hgdownload-euro.soe.ucsc.edu/goldenPath/hg19/database/simpleRepeat.txt.gz'
            ]

            for url in urls:

                try:
                    print("Trying:", url)

                    response = requests.get(url, timeout=30)
                    response.raise_for_status()

                    gzip.decompress(response.content)
                    repfile.write_bytes(response.content)

                    print("Download successful:", repfile)
                    break

                except Exception as ex:
                    print("Download failed:", str(ex)[:150])

        if not repfile.exists():

            print("Simple-repeat analysis skipped: UCSC track unavailable.")

        else:

            print("Using UCSC repeat file:", repfile)

            rt = pd.read_csv(
                repfile,
                sep='\t',
                header=None,
                usecols=[1, 2, 3],
                names=['chrom', 'start', 'end']
            )

            repeat_intervals = {}

            for ch, g in rt.groupby('chrom'):

                merged = []

                for a, b in sorted(zip(g.start, g.end)):

                    if merged and a <= merged[-1][1]:
                        merged[-1][1] = max(merged[-1][1], b)

                    else:
                        merged.append([int(a), int(b)])

                repeat_intervals[ch.removeprefix('chr')] = (
                    [x[0] for x in merged],
                    [x[1] for x in merged]
                )

            def overlaps_repeat(key):

                ch, st, en, ref, alt = key

                ch = str(ch).removeprefix('chr')

                a, b = repeat_intervals.get(ch, ([], []))

                j = bisect_right(a, max(st, en) - 1) - 1

                return j >= 0 and b[j] > st - 1

            repeat_rows = []

            for fold, (_, _, te) in enumerate(mf):

                checkpoint = OUT / f'msi_ATGC-seq_fold{fold}.pt'

                if not checkpoint.exists():
                    print(f"Skipping fold {fold}: checkpoint unavailable")
                    continue

                print(f"Processing MSI fold {fold}")

                model, v, classes = load_model(
                    'msi', 'ATGC-seq', fold
                )

                for pid in te:

                    if pid not in msi_bags:
                        continue

                    b = msi_bags[pid]

                    _, att = full_predict(
                        model, b, v,
                        attention=True
                    )

                    a = att[:, 0]

                    flag = np.array([
                        overlaps_repeat(key)
                        for key in b['key']
                    ], dtype=bool)

                    for label in [False, True]:

                        vals = a[flag == label]

                        if len(vals):

                            repeat_rows.append({
                                'patient_id': pid,
                                'fold': fold,
                                'PCR_MSI_H': my[pid],
                                'simple_repeat': label,
                                'mutations': len(vals),
                                'mean_attention': float(vals.mean()),
                                'median_attention': float(np.median(vals))
                            })

                del model

                print(f"Fold {fold} completed.")

            rep = pd.DataFrame(
                repeat_rows,
                columns=[
                    'patient_id',
                    'fold',
                    'PCR_MSI_H',
                    'simple_repeat',
                    'mutations',
                    'mean_attention',
                    'median_attention'
                ]
            )

            rep.to_csv(
                OUT / 'msi_simple_repeat_attention.csv',
                index=False
            )

            if len(rep):

                display(rep.head(10))

                fig, ax = plt.subplots(figsize=(8, 5))

                rep.boxplot(
                    column='mean_attention',
                    by=['PCR_MSI_H', 'simple_repeat'],
                    ax=ax,
                    rot=25
                )

                fig.suptitle('')

                ax.set(
                    title='Held-out MSI attention inside vs outside simple repeats',
                    ylabel='Patient-level mean attention'
                )

                plt.tight_layout()

                finish('msi_repeat_attention')

                pivot = rep.pivot(
                    index='patient_id',
                    columns='simple_repeat',
                    values='mean_attention'
                ).dropna()

                print(
                    'Patients with both mutation groups:',
                    len(pivot)
                )

                if len(pivot) and {False, True} <= set(pivot.columns):

                    print(
                        'Mean within-patient repeat minus non-repeat attention:',
                        float((pivot[True] - pivot[False]).mean())
                    )

            else:

                print("No repeat attention records generated.")

            print(
                'Repeat comparison uses patient-level summaries, '
                'not coverage-normalized mutation density.'
            )

            print('Track SHA256:', digest(repfile))

            print("Simple-repeat analysis completed.")

    else:

        print(
            'Simple-repeat comparison not run: '
            'MSI experiment unavailable or disabled.'
        )
