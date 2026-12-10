"""Learning curve for functional labels: how many saturation-editing labels from ANOTHER gene are needed?

Usage:
  python label_learning_curve.py --labeled real/labeled.csv --annotations annotations.csv ^
      --findlay findlay/findlay_variants.csv --findlay-annotations findlay/annotations_findlay.csv ^
      --brca2 brca2_strong/brca2_variants.csv --brca2-annotations brca2/annotations_brca2.csv ^
      --out results/labelcurve [--models lgbm --settings predictors independent --reps 5 --no-tune]

Two directions (the test gene is never trained on in any form):
  to_BRCA1   train = ClinVar labels of BRCA2, PALB2, ATM, CHEK2  +  n random BRCA2 functional labels; test = BRCA1 SGE
  to_BRCA2   train = ClinVar labels of BRCA1, PALB2, ATM, CHEK2  +  n random BRCA1 functional labels; test = BRCA2 SGE
n = 0 is scheme A (ClinVar only); n = all is scheme B (as in eval_reverse.py / eval_brca2.py). Subsets are stratified
by class (at least 2 of each) and redrawn for each repetition. Reported per n: AUPRC, AUROC, Brier, ECE of the
Platt-calibrated probabilities, mean over repetitions with the standard deviation across repetitions. The reference
line is AlphaMissense on the same test variants.
--upweight replicates the functional rows so that they carry as much weight as the ClinVar rows when n is small
(otherwise 25 rows among ~800 ClinVar rows can hardly move the model, and the curve would show data starvation
instead of label value). Both versions are written when --upweight both (default); the figure shows both.
Outputs: lc_runs.csv, lc_summary.csv, fig_label_curve.png/.pdf."""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from evaluate import all_metrics
from modeling import build_features, fit_predict, load_annotations
from research_v2 import SETTINGS, pub_score
from splits import region_groups

COLS = ["variant_key", "gene", "pos", "ref_aa", "alt_aa", "label"]


def stratified_subset(idx, y, n, rng):
    if n >= len(idx):
        return idx
    pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
    k_pos = int(np.clip(round(n * len(pos) / len(idx)), 2, min(len(pos), n - 2)))
    k_neg = n - k_pos
    return np.concatenate([rng.choice(pos, k_pos, replace=False), rng.choice(neg, min(k_neg, len(neg)), replace=False)])


def main(a):
    os.makedirs(a.out, exist_ok=True)
    lab = pd.read_csv(a.labeled)[COLS]
    fl = pd.read_csv(a.findlay)[COLS]
    b2 = pd.read_csv(a.brca2)[COLS]
    comb = pd.concat([lab.assign(source="clinvar"), fl.assign(source="sge1"), b2.assign(source="sge2")], ignore_index=True)
    ann = load_annotations([a.annotations, a.findlay_annotations, a.brca2_annotations])
    ann_i = ann.set_index("variant_key")
    y = comb["label"].to_numpy().astype(int)
    genes, src, keys = comb["gene"].to_numpy(), comb["source"].to_numpy(), comb["variant_key"].to_numpy()
    groups = region_groups(comb)
    cv = src == "clinvar"
    Xs = {s: build_features(comb, ann, SETTINGS[s][0], include_position=False, use_af=SETTINGS[s][1])
          for s in a.settings}
    dirs = {"to_BRCA1": dict(test=np.where(src == "sge1")[0], source=np.where(src == "sge2")[0],
                             base=np.where(cv & (genes != "BRCA1"))[0]),
            "to_BRCA2": dict(test=np.where(src == "sge2")[0], source=np.where(src == "sge1")[0],
                             base=np.where(cv & (genes != "BRCA2"))[0])}
    rng = np.random.default_rng(a.seed)
    modes = ["plain", "upweight"] if a.upweight == "both" else ["upweight" if a.upweight == "yes" else "plain"]
    recs, refs = [], []
    for dname, d in dirs.items():
        te, base, source = d["test"], d["base"], d["source"]
        am = pub_score("AlphaMissense", keys[te], ann_i); ok = np.isfinite(am)
        refs.append({"direction": dname, "reference": "AlphaMissense",
                     "auprc": average_precision_score(y[te][ok], am[ok]), "n_test": int(ok.sum()),
                     "prevalence": float(y[te].mean())})
        sizes = sorted({0, *[n for n in a.sizes if n < len(source)], len(source)})
        print(f"{dname}: test {len(te)}, ClinVar base {len(base)}, functional source {len(source)}; sizes {sizes}",
              flush=True)
        for n in sizes:
            for rep in range(a.reps if 0 < n < len(source) else 1):
                sub = stratified_subset(source, y, n, rng) if n > 0 else np.array([], dtype=int)
                for mode in modes:
                    if n == 0 and mode == "upweight":
                        continue
                    k = max(int(round(len(base) / max(len(sub), 1))), 1) if mode == "upweight" and n < len(base) else 1
                    tr = np.concatenate([base] + [sub] * k) if n > 0 else base
                    for s in a.settings:
                        for m in a.models:
                            P, _ = fit_predict(Xs[s], y, groups, tr, te, kind=m, inner_groups=genes, seed=rep,
                                               tune_models=not a.no_tune)
                            mm = all_metrics(y[te], P["platt"])
                            recs.append({"direction": dname, "n_sge": n, "mode": mode if n > 0 else "plain",
                                         "setting": s, "model": m, "rep": rep, "n_train_rows": len(tr),
                                         **{q: mm[q] for q in ("auprc", "auroc", "brier", "ece")}})
            print(f"  n={n} done", flush=True)
    R = pd.DataFrame(recs); R.to_csv(f"{a.out}/lc_runs.csv", index=False)
    ref = pd.DataFrame(refs); ref.to_csv(f"{a.out}/lc_reference.csv", index=False)
    # n = 0 and n = all have no upweighted variant: copy so each mode has a complete curve
    full = []
    for mode in ("plain", "upweight"):
        if mode not in modes:
            continue
        part = R[(R["mode"] == mode) | (R["n_sge"] == 0)].copy()
        if mode == "upweight":
            allrows = R[(R["mode"] == "plain") & (R["n_sge"] > 0) & (R["n_sge"] >= R.groupby("direction")["n_sge"].transform("max"))]
            part = pd.concat([part, allrows])
        part["mode"] = mode
        full.append(part)
    F = pd.concat(full, ignore_index=True)
    S = (F.groupby(["direction", "mode", "setting", "model", "n_sge"])
         .agg(auprc=("auprc", "mean"), auprc_sd=("auprc", "std"), auroc=("auroc", "mean"), brier=("brier", "mean"),
              ece=("ece", "mean"), reps=("rep", "nunique")).reset_index())
    S.to_csv(f"{a.out}/lc_summary.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print("\n=== AUPRC (Platt) vs number of functional labels from the other gene ===")
    print(S.round(3).to_string(index=False))
    print("\n=== AlphaMissense reference ===\n", ref.round(3).to_string(index=False))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing; skipped figure"); return
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2), sharey=False)
    for ax, dname in zip(axes, dirs):
        for (s, mode, m), g in S[S["direction"] == dname].groupby(["setting", "mode", "model"]):
            g = g.sort_values("n_sge")
            ax.errorbar(g["n_sge"], g["auprc"], yerr=g["auprc_sd"].fillna(0), marker="o", ms=3, lw=1.3, capsize=2,
                        ls="-" if mode == "plain" else "--", label=f"{s}, {m}" + (", upweighted" if mode == "upweight" else ""))
        r = ref[ref["direction"] == dname].iloc[0]
        ax.axhline(r["auprc"], color="k", ls=":", lw=1.2, label="AlphaMissense")
        ax.axhline(r["prevalence"], color="gray", ls=":", lw=0.8, label="no skill")
        ax.set_xscale("symlog", linthresh=10); ax.set_xlabel("Functional labels from the other gene (n)")
        ax.set_ylabel("AUPRC"); ax.set_title(dname.replace("_", " "), fontsize=9)
    axes[0].legend(fontsize=6, frameon=False); fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{a.out}/fig_label_curve.{ext}", dpi=300)
    print(f"\nWrote results to {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labeled", required=True)
    ap.add_argument("--annotations", default="annotations.csv")
    ap.add_argument("--findlay", required=True)
    ap.add_argument("--findlay-annotations", required=True)
    ap.add_argument("--brca2", required=True)
    ap.add_argument("--brca2-annotations", required=True)
    ap.add_argument("--out", default="results/labelcurve")
    ap.add_argument("--models", default="lgbm", type=lambda s: s.split(","))
    ap.add_argument("--settings", nargs="+", default=["predictors", "independent"])
    ap.add_argument("--sizes", nargs="+", type=int, default=[10, 25, 50, 100, 200, 400, 800, 1600])
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--upweight", choices=["both", "yes", "no"], default="both")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-tune", action="store_true")
    main(ap.parse_args())