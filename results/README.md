# Archived experimental evidence

These are saved notebook displays from `notebooks/team_8_notebook_updated.ipynb`, not a new training run. `saved_outputs/` contains the actual displayed tables and console logs plus the final report reconstructed from its notebook display. The original CSVs, model checkpoints and complete patient-level out-of-fold probabilities were not supplied. The report and status text were reconstructed from their exact displayed values; the input schema TSV was reconstructed from its static code definition. These are not newly executed experiments. See [original artifact inventory](original_artifact_inventory.csv) and [table index](table_index.csv). Do not substitute these displays for a complete raw-results archive.

## Selected completed tumour results (five folds)

| Model | Accuracy | Balanced accuracy | Macro F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| RF-ctx | 48.28% | 47.47% | 0.4608 | 0.9202 |
| MLP-ctx | 48.21% | 47.12% | 0.4586 | 0.9241 |
| Seq-sum | 48.08% | 50.38% | 0.4643 | 0.9340 |
| ATGC-seq-adaptive | 44.76% | 47.36% | 0.4315 | 0.9267 |
| ATGC-seq | 43.64% | 45.86% | 0.4237 | 0.9227 |
| Combined-MIL | 36.81% | 36.73% | 0.3439 | 0.8833 |
| Focal-MIL | 39.74% | 39.81% | 0.3699 | 0.9025 |

See `saved_outputs/tumour_summary.html` for the complete displayed comparison. These rounded values are from the original notebook/presentation. The adaptive configuration selected the standard sequence encoder in all folds; it is not evidence of a position-preserving encoder benefit.

## HNSC

| Model | Precision | Recall | F1 | Correct HNSC patients (of 507) |
|---|---:|---:|---:|---:|
| ATGC-seq | 29.27% | 14.20% | 0.1912 | 72 |
| Focal-MIL | 32.32% | 18.93% | 0.2388 | 96 |

This is a class-specific improvement, not a clinical diagnosis result or independent oral-cancer validation. HNSC includes non-oral sites.

## MSI (preliminary)

1,025 labelled patients; 410 held out over two of five outer folds. ATGC-seq accuracy 93.41%, Hybrid-MIL accuracy 90.98%. Identical saved ROC-AUC and average precision across models require checking with original predictions. The original report lists both `msi_fast` and `msi` runs; they must not be treated as independent replications. dbGENVOC was not evaluated.

## Figures

Browse [the figure index](../figures/index.csv) to locate each of the 80 original PNG notebook displays. 75 have unique names matching the original plotting calls; five earlier/repeated or display-only images are preserved separately under `figures/notebook_only/`. HTML tables use original output stems where possible; preview and aggregate displays are labelled explicitly. Their values can be rounded by notebook display, so they are not substitutes for original CSV files. New runs write to `runs/`, not this archive.
