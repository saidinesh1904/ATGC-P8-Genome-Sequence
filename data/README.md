# Data acquisition

Raw genomic data, checkpoints, and patient-level predictions are deliberately not included. Run `python main.py download` to retrieve the notebook's public inputs from their original URLs:

- MC3 public MAF: https://api.gdc.cancer.gov/data/1c8cfe5f-e52d-41ba-94da-f15ea1337efc
- TCGA CDR: https://api.gdc.cancer.gov/data/1b5f413e-a8d1-4d10-92eb-7c4ae739ed81
- hg19 FASTA: https://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/hg19.fa.gz

The expected filenames are `mc3.v0.2.8.PUBLIC.maf.gz`, `TCGA-CDR-SupplementalTableS1.xlsx`, and `hg19.fa` (automatically decompressed). `src/download_data.py` records the source URLs and hashes. An existing MC3/FASTA file is checked for basic readability, not against an externally supplied expected checksum; CDR is checked against the notebook's expected MD5.

##  dataset: dbGENVOC


### Acquisition attempts and limitations

During our attempts to retrieve bulk patient-level records from the dbGENVOC portal, the website exceeded its supported result-size limit, preventing the full requested results from being displayed or downloaded. We also attempted to contact the dataset authors by email to request the complete patient-level mutation data. The complete independent Indian cohort export and its verified provenance were not obtained within the project period.

The issue encountered was acquisition and verification of sufficiently complete patient-level mutation profiles, rather than an assertion that the database itself is unavailable. A partial set of variants is not a reliable substitute for a complete eligible mutation bag: it may alter mutation burden, SBS96 distributions and model aggregation. TCGA-derived patients must also be excluded from independent external validation to prevent overlap with training data.

### Further improvement

Acquire and verify the independent Indian oral cancer cohort, separate somatic from germline variants, distinguish WES from WGS and harmonise sequencing coverage and variant annotations where possible. Verify genome assembly and coordinate conventions, resolve patient identifiers, and check for TCGA overlap before constructing patient-level bags. The conditional implementation is in [`../src/dbgenvoc.py`](../src/dbgenvoc.py). Required input schemas are listed below. No external dbGENVOC predictions or performance metrics were obtained in the archived run.

## Optional / separate inputs

- `coverage_intervals.tsv`: `sample_id`, `chrom`, `start`, `end` (BED0 intervals); `coverage_manifest.json`: `assembly` = `GRCh37`, `coordinates` = `BED0`, and verified `source`. The archived run did not have these files and is a public-MAF approximation.
- `msi_labels.tsv`: `patient_id`, `msi_status` (`MSS`, `MSI-L`, `MSI-H`), `source`; `msi_manifest.json`: verified `independent_pcr`, `release`, `source_url`. The original label table is not included. The archived report records the cBioPortal publication study URLs and hashes; use these to independently recover and verify provenance, resolve conflicts, and prepare labels. The repository does not assert independently verified assay status merely from that manifest.
- `mantis_scores.tsv` and `mantis_manifest.json`: optional matching patient-level MANTIS comparator (not available in archived run).
- `dbgenvoc_variants.tsv`: MAF-like fields `Hugo_Symbol`, `Chromosome`, `Start_Position`, `End_Position`, `Reference_Allele`, `Tumor_Seq_Allele2`, `Tumor_Sample_Barcode`, `variant_origin`, `cohort`, `sequencing`; optional `FILTER`, `NCBI_Build`, `t_ref_count`, `t_alt_count`. `dbgenvoc_manifest.json` must document assembly GRCh37, coordinate system MAF_1_BASED, patient-level data, release and source URL. The manifest must also establish complete patient bags and an independent Indian cohort before exploratory transfer predictions. External evaluation was not completed.

These missing files must be obtained and verified before the corresponding analyses can run; the repository never generates substitute patient data.
