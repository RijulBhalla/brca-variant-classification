"""Score REVEL / AlphaMissense / ESM1b directly on the same variants as a run_baseline.py run.
Usage: python src/score_published.py --results results/lr/independent --annotations data/annotations.csv

AUPRC / AUROC are rank-based, so raw scores are valid. Brier/ECE/MCC are deliberately NOT reported
(these scores are not probabilities). REVEL and AlphaMissense were trained/tuned on data that
overlaps ClinVar: treat them as upper-bound references, not as fair competitors."""

import argparse

import pandas as pd

from evaluate import all_metrics, bootstrap_ci

PRED = {"REVEL": "REVEL_score", "AlphaMissense": "AlphaMissense_score", "ESM1b": "ESM1b_score"}


def score(results, annotations, out=None):
    p = pd.read_csv(f"{results}/baseline_predictions.csv")
    p = p[p["split"] == "leave-one-gene-out"]            # exactly one prediction per variant
    a = pd.read_csv(annotations)[["variant_key"] + list(PRED.values())]
    a["variant_key"] = a["variant_key"].astype(str).str.replace(r"^chr", "", regex=True)
    m = p.merge(a.drop_duplicates("variant_key"), on="variant_key", how="left")
    rows = []
    for name, col in PRED.items():
        for heldout, g in list(m.groupby("heldout")) + [("POOLED", m)]:
            total = len(g)
            g = g.dropna(subset=[col])
            if g["label"].nunique() < 2:
                continue
            s = g[col].to_numpy(float)
            if name == "ESM1b":                          # more negative = more damaging
                s = -s
            s = pd.Series(s).rank(pct=True).to_numpy()   # monotone transform; AUPRC/AUROC unchanged
            y = g["label"].to_numpy()
            lo, hi = bootstrap_ci(y, s, "auprc")
            r = all_metrics(y, s)
            rows.append({"predictor": name, "heldout": heldout, "coverage": len(g) / total,
                         "n": r["n"], "n_pathogenic": r["n_pathogenic"], "prevalence": y.mean(),
                         "auprc": r["auprc"], "auprc_lo": lo, "auprc_hi": hi, "auroc": r["auroc"]})
    res = pd.DataFrame(rows)
    res["auprc_minus_prevalence"] = res["auprc"] - res["prevalence"]
    res.to_csv(out or f"{results}/published_baselines.csv", index=False)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--annotations", default="data/annotations.csv")
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    print(score(a.results, a.annotations).round(3).to_string(index=False))