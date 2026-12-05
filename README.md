# P8 — ATGC: Aggregation Tool for Genomic Concepts

**Team:** Dinesh, Gowtham and Navadeep

Course project on tumour classification and microsatellite instability prediction using somatic mutations and multiple-instance learning. The project implements an ATGC-style reference, compares conventional baselines, and investigates feature fusion, attention/hybrid pooling, stratified sampling and weighted focal loss.

## View the completed experiments (no training required)

- [Executed notebook with original outputs](notebooks/team_8_notebook_updated.ipynb)
- [Results overview](results/README.md) and [original displayed tables and logs](results/saved_outputs/)
- [Extracted figures](figures/) and [figure index](figures/index.csv)
- [Presentation](docs/presentation.pdf) (the supplied 17 slides, before the live repository URL is added)

Run `python main.py summary` to view the saved-run summary without importing the training libraries or starting training. The figures were extracted from the executed notebook; they are not generated from synthetic training data. Saved figure names match the original plotting calls wherever the correspondence is verifiable. See the [output inventory](results/original_artifact_inventory.csv) and [table index](results/table_index.csv) for the original output names, recovered displays and files that are not available. Display PNGs preserve the embedded image bytes, not necessarily the original export resolution.

## Key findings

The final cohort contains 9,398 patients across 24 tumour types; preprocessing retained 3,165,989 QC records before merging and final cohort selection. Twenty-one tumour configurations completed five folds each. RF-context achieved the highest accuracy (48.28%); Seq-sum was the strongest MIL model overall (48.08% accuracy, 0.4643 macro F1). Focal-MIL scored 39.74% accuracy against the ATGC-seq reference's 43.64%, but improved HNSC recall from 14.20% (72/507) to 18.93% (96/507). Preliminary MSI accuracy was 93.41% for ATGC-seq over two of five folds. Independent dbGENVOC evaluation was not completed.

##  dataset: dbGENVOC (Indian oral cancer)


### Data acquisition challenges

- We explored the dbGENVOC portal and attempted to retrieve patient-level somatic mutation records. During bulk retrieval, we encountered a website result-size limit that prevented the complete requested results from being displayed or downloaded.
- We also attempted to contact the dataset authors by email to request access to the complete patient-level mutation data.
- Within the project period, we could not obtain and verify the complete independent Indian cohort mutation profiles and the accompanying provenance required for external evaluation.

Our MIL framework aggregates individual mutations into patient-level bags. An incomplete export could distort mutation counts, sequence-context distributions and aggregation outputs. In addition, TCGA-derived records in dbGENVOC must be separated from the independent Indian cohort to avoid training–evaluation overlap. We therefore used TCGA MC3 for the primary experiments rather than report potentially misleading external results.

We implemented a conditional dbGENVOC integration pipeline in [`src/dbgenvoc.py`](src/dbgenvoc.py), with input requirements documented in [data/README.md](data/README.md). **The pipeline was not executed on dbGENVOC data, and no independent oral cancer validation result is claimed.**

### Further improvement: independent oral cancer validation

Our principal next step is to obtain complete patient-level somatic mutation profiles from dbGENVOC, verify their provenance and genome assembly, harmonise sequencing and variant annotations, exclude TCGA-overlapping patients, and evaluate ATGC-seq and Focal-MIL on the independent Indian oral cancer cohort. The observed improvement in TCGA HNSC classification motivates this work but does not establish transfer performance on dbGENVOC.

## Repository layout

```text
main.py                 CLI entry point (summary by default)
src/
  config.py              Hyperparameters, run state and model configurations
  download_data.py       Public data acquisition and provenance
  preprocessing.py       MAF QC, sequence/context/position encoding, patient bags
  dataset.py             Patient splits, vocabularies, sampling and batch tensors
  models.py              Strand-aware CNN, ATGC and proposed MIL architectures
  losses.py              Weighted cross-entropy / focal loss
  baselines.py           Logistic regression, random forest and MLP
  train.py               Encoder positive control, MIL training and checkpoints
  inference.py           Chunked prediction over mutation bags
  evaluate.py            Metrics, OOF predictions, bootstrap and calibration
  interpretability.py    Motifs, attention, deletion tests and clustering
  msi.py                 Preliminary MSI training and repeat analysis
  dbgenvoc.py            Conditional external evaluation
  report.py              Report generation
  utils.py               File hashing and plotting helpers
data/README.md           Data links and input schemas
notebooks/               Original notebook with saved outputs
results/                 Archived displayed evidence
figures/                 Recovered original PNG displays
docs/                    Supplied presentation
tests/                   Lightweight functional checks
```

## Future reproduction (optional; expensive)

Use a compatible GPU-enabled environment (recorded environment: Python 3.13.16, PyTorch 2.11.0+cu130, NumPy 2.1.3 and pandas 2.3.3). Dependencies are not a fully locked environment. See [data instructions](data/README.md) before running. For a fresh run:

```bash
pip install -r requirements.txt
python main.py download
python main.py preprocess
python main.py train --run-dir runs/reproduction
python main.py evaluate --run-dir runs/reproduction
python main.py interpret --run-dir runs/reproduction
# Only with verified extra input files:
python main.py msi --run-dir runs/reproduction
python main.py external --run-dir runs/reproduction
```

`python main.py all` performs the full sequence, including optional stages when their inputs are present. `--resume` reuses compatible checkpoints and matched baseline predictions in an existing run. Do not reuse a directory after changing data, seeds or training settings; use a new directory. `--quick` reduces the protocol and is not comparable to the reported run. `--models` and `--skip-baselines` permit selective execution; `--extra-models` adds research configurations not completed in the archived tumour run. Output generated by these commands goes to `runs/`, separate from the saved experimental evidence.

## Implementation and reproducibility

The repository separates the original notebook computations into reusable Python modules with a command-line interface. The original executed notebook is retained unchanged as the evidence for the reported experiments. The default tumour model configurations correspond to the completed run; the adaptive sequence reference was evaluated separately, even though the standard encoder was selected in every fold.

During the notebook experiments, the sequence positive-control plotting setup was completed in a subsequent cell, and the encoder selection results were recovered. The long initial training run was stopped and the priority model configurations were resumed to complete the main comparisons within the available computational budget. Later cells use the corrected metric implementation. The archived results reflect the completed experiments, not the unfinished individual ablations or repeat-seed experiments. The notebook preserves this execution history.

The modular implementation has undergone syntax/import checks and lightweight functional tests. Full real-data retraining and end-to-end validation of the modular implementation have not been performed. The original dataset files, checkpoints and full prediction CSVs are not included; the available evidence is preserved in the notebook and the results archive. Lightweight tests use only temporary synthetic fixtures and do not generate reported project results.

```bash
python -m compileall -q src main.py
python -m unittest discover -s tests -v
python main.py summary
```

## Limitations

Public-MAF approximation without original coverage filtering; no demonstrated benefit of the position-preserving encoder; individual ablations and repeated seeds incomplete; preliminary MSI (identical AUC/AP needs verification); no dbGENVOC evaluation. Attention is not proof of biological causality. HNSC is broader than oral cancer. Checkpoints, original CSV predictions/logs and verified additional data inputs were not supplied. This research prototype is not a clinical diagnostic model.

## Further improvement

The main priority is independent evaluation on the dbGENVOC cohort after acquiring complete, verified patient-level somatic mutation profiles. Additional work includes complete controlled ablations, repeated-seed experiments, coverage harmonisation, and completing and verifying all MSI folds.

## Reference

Anaya et al., *Multiple-instance learning of somatic mutations for the classification of tumour type and the prediction of microsatellite status*, Nature Biomedical Engineering **8**, 57–67 (2024). https://doi.org/10.1038/s41551-023-01120-3
