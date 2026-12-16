# Gene-aware classification of rare germline missense variants in breast cancer genes

CS 184A/284A, Fall 2026. Rijul Singh Bhalla.

Classifies rare missense variants in BRCA1, BRCA2, PALB2, ATM and CHEK2 (ClinVar labels, dbNSFP 5.4a features) with grouped evaluation, calibration and selective prediction, and tests the models on two independent saturation-genome-editing (SGE) datasets: BRCA1 (Findlay et al. 2018) and BRCA2 (Sahu et al.).

Run every script from the `project/` directory, for example `python src/robustness.py --help`. All scripts in `src/` import each other by plain module name, so keep them together in that one folder.

## Files in project/

| File | Description |
|---|---|
| `README.md` | This file. |
| `project.ipynb` | Demonstration notebook (runs in under 1 minute on the sample data in `data/`). |
| `project.html` | The same notebook with all outputs shown. |
| `FinalReport.pdf` | The final report (also submitted separately). |

## data/ (sample data, 5 MB or less in total)

| File | Description |
|---|---|
| `data/labeled.csv` | The 801 ClinVar-labeled missense variants (review status of 2 stars or more) with gene, position, amino acids and label. |
| `data/annotations.csv` | dbNSFP annotations (conservation, allele frequency, REVEL, AlphaMissense, ESM1b) for the ClinVar variants. |
| `data/findlay_variants.csv` | BRCA1 SGE test variants with functional labels (Findlay et al. 2018). |
| `data/annotations_findlay.csv` | dbNSFP annotations for the BRCA1 SGE variants. |
| `data/brca2_variants.csv` | BRCA2 SGE test variants with functional labels (Sahu et al.). |
| `data/annotations_brca2.csv` | dbNSFP annotations for the BRCA2 SGE variants. |
| `data/chek2_variants.csv` | CHEK2 yeast-complementation test variants with functional labels (third external set; prepared, evaluation pending). |
| `data/annotations_chek2.csv` | dbNSFP annotations for the CHEK2 test variants. |
| `data/results/` | Small result files used by the report and notebook (`rb_main.csv`, `ea_top_errors.csv`, `lc_summary.csv`, `table_*.csv`). |

Large raw downloads are not included. Put them in `data/raw/` (ignored by git; see "Data sources" below).

## src/ (all code)

**Data preparation (scrapes, downloads and reshapes public data; written with AI assistance)**

| File | Description |
|---|---|
| `src/curate_clinvar.py` | Filters the ClinVar `variant_summary` file to single-nucleotide missense variants in the five genes and builds the labeled set (`labeled.csv`) and the VUS set. |
| `src/list_dbnsfp_columns.py` | Lists the column names of the dbNSFP file by reading only its header. |
| `src/fetch_dbnsfp.py` | Fetches the dbNSFP rows for our variants with tabix range requests (no full download); `--region` mode fetches every row of a gene region. |
| `src/prepare_annotations.py` | Turns the raw dbNSFP rows into `annotations.csv`, one row per variant, matching transcripts by protein change. |
| `src/add_extra_scores.py` | Turns raw dbNSFP rows for 16 extra score columns into `annotations_extra.csv`. |
| `src/prepare_findlay.py` | Converts the Findlay et al. 2018 BRCA1 SGE supplement into the external test table. |
| `src/prepare_brca2.py` | Converts the Sahu et al. BRCA2 SGE supplement into the second external test table (all classes or `--labels strong`). |
| `src/prepare_chek2.py` | Converts the CHK2 yeast-complementation map (tables S5 and S6) into a third external test table, mapping single-nucleotide changes to GRCh38 through dbNSFP's canonical transcript. |
| `src/make_synthetic.py` | Generates small synthetic data used only to smoke-test the scripts. |

**Core modeling (features, splits, models, calibration, metrics)**

| File | Description |
|---|---|
| `src/features.py` | Builds substitution, conservation, allele-frequency and published-predictor features. |
| `src/splits.py` | Grouped splits: leave-one-gene-out and region-block. |
| `src/modeling.py` | Shared model code: feature builder, logistic regression, LightGBM, MLP, nested-CV tuning, annotation loading. |
| `src/calibrate.py` | Platt scaling and isotonic regression. |
| `src/evaluate.py` | AUPRC, AUROC, MCC, Brier score, ECE, bootstrap intervals and selective-prediction curves. |
| `src/run_baseline.py` | Driver for the baseline run: splits, models, calibration and metrics on the ClinVar set. |
| `src/run_ablations.py` | Runs every feature ablation and model, and builds the summary tables. |
| `src/score_published.py` | Scores REVEL, AlphaMissense and ESM1b directly on the same variants. |
| `src/score_vus.py` | Scores the ClinVar VUS set with a model trained on the labeled variants. |

**External validation and follow-up experiments**

| File | Description |
|---|---|
| `src/eval_brca1.py` | Trains on the other genes and tests on the BRCA1 SGE data. |
| `src/eval_brca2.py` | Tests on BRCA2 SGE, a gene never seen in training, under training schemes A, B and C. |
| `src/eval_reverse.py` | Reverse direction: ClinVar plus BRCA2 editing labels, tested on BRCA1. |
| `src/research_v2.py` | Round 2: why performance drops outside ClinVar, region-held-out SGE folds, in-domain labels. |
| `src/recalibration_curve.py` | How many local labels are needed to repair calibration (Platt refit on 10 to 400 labels). |
| `src/feature_analysis.py` | Number versus composition of features: random subsets, forward selection, PCA, data size, 16 extra scores. |
| `src/label_learning_curve.py` | Learning curve: how many editing labels from another gene are needed. |
| `src/selective_external.py` | Selective prediction and confidence reliability on the external sets. |
| `src/error_analysis.py` | Where and on which substitutions the model fails (regions, domains, substitution types, top errors). |
| `src/robustness.py` | Protein-change-collapsed paired bootstrap against AlphaMissense, subgroup intervals and seed variability. |

**Outputs (written with AI assistance)**

| File | Description |
|---|---|
| `src/make_figures.py` | Builds the paper figures and tables (`fig_*.png/pdf`, `table_*.csv`) from the result files. |
| `src/make_report.py` | Assembles the run reports from the result files. |

## Typical run order (from project/)

```
python src/curate_clinvar.py ...           # labels
python src/fetch_dbnsfp.py ...             # annotations (needs the dbNSFP file or network)
python src/prepare_annotations.py ...
python src/run_baseline.py ...             # Section 5.1 to 5.3
python src/run_ablations.py ...            # Section 5.2
python src/prepare_findlay.py ...          # external data
python src/prepare_brca2.py --labels strong ...
python src/prepare_chek2.py ...            # third external set (data prepared; evaluation pending)
python src/eval_brca1.py ...               # Section 5.4
python src/eval_brca2.py ...               # Section 5.7
python src/eval_reverse.py ...
python src/research_v2.py ...              # Section 5.5
python src/recalibration_curve.py ...      # Section 5.6
python src/feature_analysis.py ...         # Section 5.8
python src/label_learning_curve.py ...     # Section 5.9
python src/selective_external.py ...       # Section 5.10
python src/error_analysis.py ...           # Section 5.10
python src/robustness.py ...               # Table 2 and Appendix
python src/make_figures.py ...             # figures and tables
```

Each script prints its full usage with `--help`.

## Data sources (not included; download size too large)

- ClinVar `variant_summary.txt.gz` (GRCh38): https://ftp.ncbi.nlm.nih.gov/pub/clinvar/tab_delimited/
- dbNSFP 5.4a (GRCh38) and its `.tbi` index: https://www.dbnsfp.org
- Findlay et al. 2018 supplementary table (BRCA1 SGE), Nature 562:217-222.
- Sahu et al. supplementary table (BRCA2 SGE).
- CHK2 missense variant effect map (yeast complementation), tables S5 (`mmc2.csv`) and S6 (`mmc3.csv`) from the article's supplement: https://pmc.ncbi.nlm.nih.gov/articles/PMC11639082/ (also MaveDB `urn:mavedb:00001205-a-1`). Check each dataset's licence before redistributing it.

Expected layout of `data/raw/` (not committed): `variant_summary.txt.gz` (ClinVar snapshot of 25 Nov 2026), `NIHMS1501643-supplement-2.xlsx` (Findlay), `41586_2024_8388_MOESM3_ESM.xlsx` (Sahu), `mmc2.csv`, `mmc3.csv` (CHK2) and `dbNSFP5.4a_grch38.gz.tbi` (index; the dbNSFP data file itself is read over a private link, kept in the `DBNSFP_URL` environment variable).