"""How many local (in-domain) labels does it take to repair calibration?

Takes the ClinVar-only models from research_v2.py (v2_predictions.csv, condition 'clinvar'), and for
n = 0, 10, 25, ... labeled SGE variants refits ONLY a Platt map on logit(p) using those n variants,
then scores the remaining SGE variants. Calibration sets are drawn by 10-residue blocks so that the
calibration and test variants come from different protein regions. No model is retrained.
Ranking (AUPRC) cannot change under a monotone map; this measures ECE and Brier only.

Usage:
  python src/recalibration_curve.py --predictions results/v2/v2_predictions.csv ^
      --findlay data/findlay_variants.csv --out results/v2 [--reps 100]"""

import argparse

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from evaluate import all_metrics


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def main(a):
    P = pd.read_csv(a.predictions)
    P = P[(P["condition"] == "clinvar") & (P["repeat"] == 0)]
    fl = pd.read_csv(a.findlay).drop_duplicates("variant_key").set_index("variant_key")
    rng = np.random.default_rng(0)
    rows = []
    for (setting, model), g in P.groupby(["setting", "model"]):
        g = g.drop_duplicates("variant_key").reset_index(drop=True)
        y, z = g["label"].to_numpy(int), logit(g["p_platt"].to_numpy())
        block = (fl.loc[g["variant_key"], "pos"].to_numpy(int) // 10)
        ub = np.unique(block)
        base = all_metrics(y, g["p_platt"].to_numpy())
        rows.append({"setting": setting, "model": model, "n_cal": 0, "ece": base["ece"], "brier": base["brier"],
                     "ece_sd": 0.0, "brier_sd": 0.0, "reps_used": 1})
        for n in a.sizes:
            e, b = [], []
            for _ in range(a.reps):
                order = rng.permutation(ub)
                cal = np.zeros(len(y), bool)
                for blk in order:
                    cal |= block == blk
                    if cal.sum() >= n:
                        break
                te = ~cal
                if len(np.unique(y[cal])) < 2 or len(np.unique(y[te])) < 2 or te.sum() < 50:
                    continue
                lr = LogisticRegression(C=1e6, max_iter=1000).fit(z[cal].reshape(-1, 1), y[cal])
                m = all_metrics(y[te], lr.predict_proba(z[te].reshape(-1, 1))[:, 1])
                e.append(m["ece"]); b.append(m["brier"])
            if e:
                rows.append({"setting": setting, "model": model, "n_cal": n, "ece": np.mean(e), "brier": np.mean(b),
                             "ece_sd": np.std(e), "brier_sd": np.std(b), "reps_used": len(e)})
        prev = y.mean()
        rows.append({"setting": setting, "model": model, "n_cal": -1, "ece": np.nan,
                     "brier": prev * (1 - prev), "ece_sd": 0, "brier_sd": 0, "reps_used": 0})   # always predict base rate
    t = pd.DataFrame(rows)
    t.to_csv(f"{a.out}/recalibration_curve.csv", index=False)
    pd.set_option("display.width", 200)
    print("n_cal = 0 is the uncalibrated ClinVar-trained model; n_cal = -1 is the Brier of always predicting the base rate")
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--findlay", required=True)
    ap.add_argument("--out", default="results/v2")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--sizes", default="10,25,50,100,200,400", type=lambda s: [int(x) for x in s.split(",")])
    main(ap.parse_args())