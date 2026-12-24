# Functional labels and the calibration of ClinVar-trained missense classifiers

Rijul Singh Bhalla. Started as the CS 184A/284A project (Fall 2026); continued independently since 2026-12-15 as a research project, with a workshop paper as the target.

**Claim.** Classifiers of rare missense variants in breast-cancer genes (BRCA1, BRCA2, PALB2, ATM, CHEK2; ClinVar labels, dbNSFP 5.4a features) look excellent inside ClinVar (pooled leave-one-gene-out AUPRC 0.98) but are badly calibrated on a new gene's functional data. Adding functional labels from *other* genes' assays repairs calibration relative to ClinVar-only training on BRCA1, BRCA2, CHEK2 and PALB2, and beyond a base-rate correction on Brier in all four and on ECE in three (the PALB2 ECE gain holds in 4 of 5 seeds, so the pre-specified rule is not met there). Ranking gains are established on BRCA1 and BRCA2 but not on CHEK2 or PALB2, and no functional-label model is distinguishable from AlphaMissense at the ClinVar base size. The target gene's own labels are never used.

Status: working paper (`paper/main.tex`). The analysis configuration was chosen after the first CHEK2 run, and the target analyses share labels, so results are exploratory. PALB2 was run once as a fourth gene; with 102 loss-of-function variants it can confirm a calibration effect but not a ranking one.

## Quick start

```
pip install -r requirements.txt jupyter
jupyter notebook reproduce_paper.ipynb
```

`reproduce_paper.ipynb` lays out the methodology as a timeline and re-creates every number in the paper. It has three modes (set `MODE` in its first code cell):

| Mode | What it does | Time |
|---|---|---|
| `read` (default) | Loads the saved results in `results/`, rebuilds the paper tables and figures, checks the numbers against the paper | seconds |
| `quick` | Re-runs every stage with small settings into `_quick/` (does not touch `results/`; numbers differ from the paper; add `_quick/` to `.gitignore`) | minutes |
| `full` | Re-runs every stage with the paper's settings into `results/` (needs `FORCE = True` to overwrite) | hours |

Run everything from the project root (the folder containing `src/` and `data/`). All scripts in `src/` import each other by plain module name, so keep them together in that one folder.

## Layout

```
README.md
reproduce_paper.ipynb     methodology timeline + reproduction of all paper results
requirements.txt
docs/analysis_plan.md     question, fixed configuration, decision rules, status of evidence (export from the plan doc)
paper/                    main.tex, references.bib, make_*.py, tables/, figures/
src/                      all analysis code
data/                     prepared inputs (see below); data/raw/ is not committed
results/                  outputs of the runs used in the paper
```

The course submission (`FinalReport.pdf`, `project.ipynb`, `project.html`) is no longer on the main branch. It is preserved at the git tag `v1.0-course-submission` (`git checkout v1.0-course-submission`).

## data/

| File | Description |
|---|---|
| `labeled.csv` | The 801 ClinVar-labeled missense variants (review status of 2 stars or more): gene, position, amino acids, label. |
| `annotations.csv` | dbNSFP annotations (conservation, allele frequency, REVEL, AlphaMissense, ESM1b) for those variants. |
| `findlay_variants.csv`, `annotations_findlay.csv` | BRCA1 functional test set: saturation genome editing, Findlay et al., Nature 562:217 (2018). |
| `brca2_variants.csv`, `annotations_brca2.csv` | BRCA2 functional test set: SGE in HAP1 cells, exons 15 to 26 (residues 2481 to 3186), strong pathogenic (502) and strong benign (3,661) tiers; Huang et al., Nature 638:528 (2025). |
| `chek2_variants.csv`, `annotations_chek2.csv` | CHEK2 functional test set: yeast complementation, high-quality set, loss of function below 0.5; Gebbia et al., AJHG 111:2675 (2024). |
| `palb2_variants.csv`, `annotations_palb2.csv` | PALB2 functional test set: PARP-inhibitor depletion screen in mouse ES cells, coiled-coil and WD40 domains; damaging = 1, functional = 0, intermediate dropped; single-nucleotide-reachable changes on ENST00000261584 (1,511 variants, 102 loss of function); Boonen et al., Nat Commun 17:775 (2026). CC BY-NC-ND: not committed. |

Large raw downloads are not included. Put them in `data/raw/` (ignored by git). Expected layout: `variant_summary.txt.gz` (ClinVar snapshot of 25 Nov 2026), `NIHMS1501643-supplement-2.xlsx` (Findlay), `41586_2024_8388_MOESM3_ESM.xlsx` (Huang, Table S3), `mmc2.csv` and `mmc3.csv` (CHEK2 supplement tables S5 and S6), the PALB2 Supplementary Data 1 xlsx (Boonen; the other five supplementary files are not needed), and `dbNSFP5.4a_grch38.gz.tbi` (index only; the dbNSFP data file is read over a private link kept in the `DBNSFP_URL` environment variable, never committed).

## src/

**Data preparation (run once; needs the raw downloads)**

| File | Description |
|---|---|
| `curate_clinvar.py` | Filters ClinVar to single-nucleotide missense variants in the five genes and builds `labeled.csv` and the VUS set. |
| `list_dbnsfp_columns.py` | Lists the dbNSFP column names by reading only the header. |
| `fetch_dbnsfp.py` | Fetches dbNSFP rows for our variants with tabix range requests (`--region` fetches a whole gene region). |
| `prepare_annotations.py` | Turns raw dbNSFP rows into `annotations.csv`, one row per variant. |
| `add_extra_scores.py` | Adds 16 extra score columns (`annotations_extra.csv`). |
| `prepare_findlay.py` | Findlay et al. supplement to the BRCA1 test table. |
| `prepare_brca2.py` | Huang et al. supplement to the BRCA2 test table (`--labels strong` for the strong tiers). |
| `prepare_chek2.py` | CHEK2 yeast-complementation map to the CHEK2 test table. |
| `prepare_palb2.py` | Boonen et al. Supplementary Data 1 to the PALB2 test table. Takes single-nucleotide reachability from dbNSFP region rows (`--dbnsfp data/dbnsfp_palb2_region.tsv`) and aborts if residue numbering disagrees. |
| `make_synthetic.py` | Synthetic data for smoke tests only. |

**Core modeling**

| File | Description |
|---|---|
| `features.py`, `modeling.py` | Feature builder, logistic regression, LightGBM, MLP, nested-CV tuning. |
| `splits.py` | Grouped splits: leave-one-gene-out and region-block. |
| `calibrate.py`, `evaluate.py` | Platt and isotonic calibration; AUPRC, AUROC, MCC, Brier, ECE, bootstrap intervals. |
| `run_baseline.py`, `make_report.py` | ClinVar baseline and its summary table (`results/baseline/summary_table.csv`). |
| `run_ablations.py`, `score_published.py`, `score_vus.py` | Feature ablations, published-predictor scores, VUS scoring. |

**Functional-label analysis (the paper)**

| File | Description |
|---|---|
| `eval_external.py` | Gene-agnostic external test: train on ClinVar labels of other genes, with or without functional labels from the other sets (schemes A, B, optional C); recalibration; paired comparisons. Writes `results/chek2/`, which feeds Figure 3. |
| `label_curve_external.py` | The learning curve: `plain`, `only` and `upweight` schemes, the size-matched control, the base-rate comparator `A+prior_shift`, the residue-clustered paired bootstrap, and the pre-specified rule (`rule_met`). One run per target; writes `results/<tag>_curve/`. |

**Course-project analyses (kept for reference)**

`eval_brca1.py`, `eval_brca2.py`, `eval_reverse.py`, `research_v2.py` (in-gene, region-held-out SGE folds), `recalibration_curve.py`, `feature_analysis.py`, `label_learning_curve.py`, `selective_external.py`, `error_analysis.py`, `robustness.py`, `src/make_figures.py` (course figures and tables).

## paper/

| File | Description |
|---|---|
| `main.tex`, `references.bib` | The manuscript. |
| `make_tables.py` | Main paired table (`tables/table_main.tex`) from the four `*_paired.csv` files. |
| `make_external_table.py` | Table 1, in-ClinVar versus external performance (`tables/table_external.tex`). Takes `--logo results/baseline/summary_table.csv`. |
| `make_figures.py` | Figures 1 to 3 (`figures/`). Not the same file as `src/make_figures.py`. |

Build: `python paper/make_tables.py`, `python paper/make_external_table.py --logo results/baseline/summary_table.csv`, `python paper/make_figures.py`, then `cd paper && latexmk -pdf main.tex`.

## Run order (from the project root)

```
# 0. data preparation (once)
python src/curate_clinvar.py ...
python src/fetch_dbnsfp.py ...
python src/prepare_annotations.py ...
python src/prepare_findlay.py ...
python src/prepare_brca2.py --labels strong ...
python src/prepare_chek2.py ...
python src/fetch_dbnsfp.py ... --region ...      # PALB2 region rows
python src/prepare_palb2.py ...

# 1. ClinVar baseline
python src/run_baseline.py --labeled data/labeled.csv --setting predictors --model lgbm --out results/baseline
python src/make_report.py --results results/baseline

# 2. functional-label runs, one per target (findlay = BRCA1)
python src/label_curve_external.py --labeled data/labeled.csv --annotations data/annotations.csv \
    --sge findlay=data/findlay_variants.csv,data/annotations_findlay.csv \
          brca2=data/brca2_variants.csv,data/annotations_brca2.csv \
          chek2=data/chek2_variants.csv,data/annotations_chek2.csv \
    --target chek2 --tag chek2 --out results/chek2_curve --models lgbm --settings predictors
# PALB2 (run once, fourth functional set added to --sge; the earlier three targets use the three-set list above)
python src/label_curve_external.py ... --sge findlay=... brca2=... chek2=... palb2=data/palb2_variants.csv,data/annotations_palb2.csv \
    --target palb2 --tag palb2 --out results/palb2_curve --models lgbm --settings predictors
python src/eval_external.py ... --target chek2 --out results/chek2 --models lgbm --settings predictors --repeats 5

# 3. tables, figures, paper (see paper/ above)
```

Each script prints its full usage with `--help`. On Windows `cmd`, put each command on one line (or use `^` for line continuation). The notebook runs all of this for you, in the right order, without shell syntax differences.

## Licences and data provenance

| Data | Licence | Note |
|---|---|---|
| ClinVar | public domain | |
| dbNSFP 5.4a | academic licence | access link kept in `DBNSFP_URL`; never commit it |
| Findlay et al. 2018 (BRCA1) | not verified | treat derived tables as not redistributable |
| Huang et al. 2025 (BRCA2) | CC BY-NC-ND 4.0 | derived tables such as `brca2_variants.csv` must not be redistributed publicly |
| Gebbia et al. 2024 (CHEK2) | CC BY 4.0 | may be shared with attribution |
| Boonen et al. 2026 (PALB2) | CC BY-NC-ND 4.0 | derived tables (`palb2_variants.csv`, `annotations_palb2.csv`, `dbnsfp_palb2_*.tsv`) must not be redistributed publicly |

Keep the repository private until these are settled for the files in `data/`.