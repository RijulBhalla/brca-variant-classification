"""Run every ablation x model, make reports, score published predictors, and build summary tables.

Usage:
  python src/run_ablations.py --labeled data/labeled.csv --annotations data/annotations.csv --out results
  python src/run_ablations.py ... --models lr lgbm --configs independent independent_noaf   (subset)

Outputs (in --out):
  <model>/<config>/...        everything run_baseline.py + make_report.py write
  <model>/<config>/published_baselines.csv   (written for the first model only; same variants)
  ablation_summary.csv        pooled metrics, Platt-calibrated, every config x model x split
  ablation_per_gene.csv       leave-one-gene-out AUPRC per held-out gene
  published_summary.csv       REVEL / AlphaMissense / ESM1b on each config's variant set
"""

import argparse
import contextlib
import io
import time

import pandas as pd

import make_report
import score_published
from run_baseline import run

# Ablations from the proposal: published predictors, allele frequency, gene identity.
CONFIGS = {
    "substitution":     dict(setting="substitution"),
    "independent":      dict(setting="independent"),                    # setting (a)
    "independent_noaf": dict(setting="independent", use_af=False),      # drop allele frequency
    "independent_gene": dict(setting="independent", gene_onehot=True),  # gene-aware (region split only)
    "predictors":       dict(setting="predictors"),                     # setting (b)
    "independent_rare": dict(setting="independent", max_af=0.01),       # rare variants only
}


def main(labeled, annotations, out, models, configs):
    summ, per_gene, pub = [], [], []
    for cfg in configs:
        for i, model in enumerate(models):
            d = f"{out}/{model}/{cfg}"
            t0 = time.time()
            print(f"\n=== {model} / {cfg} ===", flush=True)
            run(labeled, d, annotations, model=model, verbose=False, **CONFIGS[cfg])
            with contextlib.redirect_stdout(io.StringIO()):
                make_report.main(d)
            print(f"done in {time.time() - t0:.0f}s", flush=True)

            s = pd.read_csv(f"{d}/summary_table.csv")
            s = s[s["calibration"] == "platt"].drop(columns=["model", "setting"], errors="ignore")
            s.insert(0, "config", cfg)
            s.insert(1, "model", model)
            summ.append(s[s["heldout"] == "POOLED"])
            per_gene.append(s[(s["split"] == "leave-one-gene-out") & (s["heldout"] != "POOLED")])
            if i == 0:   # published predictors depend only on the variant set, not the model
                r = score_published.score(d, annotations)
                r.insert(0, "config", cfg)
                pub.append(r)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", None)
    summ = pd.concat(summ)
    summ.to_csv(f"{out}/ablation_summary.csv", index=False)
    pd.concat(per_gene).to_csv(f"{out}/ablation_per_gene.csv", index=False)
    pub = pd.concat(pub)
    pub.to_csv(f"{out}/published_summary.csv", index=False)

    for split in summ["split"].unique():
        t = summ[summ["split"] == split]
        print(f"\n=== POOLED AUPRC - prevalence, {split} (Platt) ===")
        print(t.pivot(index="config", columns="model", values="auprc_minus_prevalence").round(3))
        print(f"--- POOLED AUPRC, {split} ---")
        print(t.pivot(index="config", columns="model", values="auprc").round(3))
    print("\n=== Published predictors, pooled leave-one-gene-out (same variants per config) ===")
    p = pub[pub["heldout"] == "POOLED"]
    print(p.pivot(index="config", columns="predictor", values="auprc").round(3))
    print(f"\nWrote ablation_summary.csv, ablation_per_gene.csv, published_summary.csv to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", required=True)
    ap.add_argument("--annotations", default="data/annotations.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--models", nargs="+", default=["lr", "lgbm", "mlp"], choices=["lr", "lgbm", "mlp"])
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    a = ap.parse_args()
    main(a.labeled, a.annotations, a.out, a.models, a.configs)