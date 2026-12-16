"""Selective prediction on the external (saturation-editing) test sets: is the model's confidence trustworthy
on genes it has not seen?

Usage:
  python src/selective_external.py --preds results/brca2/b2_predictions.csv results/reverse/rv_predictions.csv ^
      --names BRCA2 BRCA1 --annotations data/annotations.csv data/annotations_findlay.csv data/annotations_brca2.csv ^
      --out results/selective [--plot-model lgbm --plot-setting independent]

Inputs are the prediction files written by eval_brca2.py (b2_predictions.csv) and eval_reverse.py
(rv_predictions.csv); --names gives the test gene of each file, in the same order.

For every (test gene, training scheme, setting, model):
  * probabilities are averaged over repeats per variant (Platt-calibrated by default; --cal raw|isotonic);
  * confidence = |p - 0.5|; variants are ranked by confidence and the top `coverage` fraction is classified at 0.5;
  * reported per coverage: accuracy, balanced accuracy, PPV, NPV, fraction called pathogenic, and the mean predicted
    probability against the observed loss-of-function rate among the confident predicted-pathogenic / predicted-benign
    calls (sel_topbins.csv) -- the direct test of "are the most confident calls the most reliable?".
  * 95% bootstrap intervals (resampling variants and re-ranking) for balanced accuracy.
Reference: AlphaMissense and REVEL used the same way, confidence = |score - midpoint| (midpoints 0.452 and 0.5: the
middle of AlphaMissense's published ambiguous band and the REVEL convention). Reference scores are not trained on the
test labels, but they were not calibrated on them either, so read them as a threshold-based comparison, not a
calibration comparison.
Outputs: sel_curves.csv, sel_topbins.csv, sel_summary.txt, fig_selective_<gene>_<setting>.png/.pdf."""

import argparse
import os

import numpy as np
import pandas as pd

from modeling import load_annotations
from research_v2 import pub_score

COVS = np.round(np.arange(0.1, 1.01, 0.1), 2)
REF = {"AlphaMissense": 0.452, "REVEL": 0.5}


def call_metrics(y, pred):
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    n = len(y)
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    return {"n": n, "accuracy": (tp + tn) / n if n else np.nan,
            "balanced_accuracy": np.nanmean([sens, spec]) if not (np.isnan(sens) and np.isnan(spec)) else np.nan,
            "ppv": tp / (tp + fp) if tp + fp else np.nan, "npv": tn / (tn + fn) if tn + fn else np.nan,
            "frac_called_pathogenic": float(pred.mean()) if n else np.nan}


def curve(y, p, thr=0.5, covs=COVS):
    """Metrics for the top-`cov` fraction of variants by |p - thr|, classified at thr."""
    order = np.argsort(-np.abs(p - thr), kind="stable")
    rows = []
    for c in covs:
        k = max(int(round(c * len(y))), 1)
        idx = order[:k]
        rows.append({"coverage": float(c), **call_metrics(y[idx], (p[idx] >= thr).astype(int))})
    return rows


def boot_ba(y, p, thr, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    out = np.full((n_boot, len(COVS)), np.nan)
    for b in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        out[b] = [r["balanced_accuracy"] for r in curve(y[i], p[i], thr)]
    return np.nanquantile(out, 0.025, axis=0), np.nanquantile(out, 0.975, axis=0)


def top_bins(y, p, gene, cfg):
    """Predicted-pathogenic / predicted-benign calls split into confidence tertiles: predicted vs observed."""
    rows = []
    for side, mask in (("predicted pathogenic", p >= 0.5), ("predicted benign", p < 0.5)):
        yy, pp = y[mask], p[mask]
        if len(yy) < 6:
            continue
        conf = np.abs(pp - 0.5)
        q = np.quantile(conf, [1 / 3, 2 / 3])
        for name, sel in (("least confident third", conf <= q[0]),
                          ("middle third", (conf > q[0]) & (conf <= q[1])),
                          ("most confident third", conf > q[1])):
            if sel.sum() == 0:
                continue
            rows.append({"test_gene": gene, **cfg, "side": side, "bin": name, "n": int(sel.sum()),
                         "mean_pred_prob": float(pp[sel].mean()), "observed_lof_rate": float(yy[sel].mean())})
    return rows


def main(a):
    os.makedirs(a.out, exist_ok=True)
    ann = load_annotations(a.annotations).set_index("variant_key")
    curves, bins, lines = [], [], []
    boots = {}
    for path, gene in zip(a.preds, a.names):
        d = pd.read_csv(path)
        pc = f"p_{a.cal}"
        for (sch, st, mod), g in d.groupby(["scheme", "setting", "model"]):
            m = g.groupby("variant_key").agg(label=("label", "first"), p=(pc, "mean")).reset_index()
            y, p = m["label"].to_numpy().astype(int), m["p"].to_numpy()
            cfg = {"scheme": sch, "setting": st, "model": mod}
            for r in curve(y, p):
                curves.append({"test_gene": gene, **cfg, "reference": "", **r})
            bins += top_bins(y, p, gene, cfg)
            if mod == a.plot_model and st in a.plot_setting:
                lo, hi = boot_ba(y, p, 0.5, a.boot)
                boots[(gene, sch, st)] = (lo, hi)
        # reference scores on the same variants as the first configuration
        g0 = d.groupby("variant_key").agg(label=("label", "first")).reset_index()
        for name, thr in REF.items():
            s = pub_score(name, g0["variant_key"].to_numpy(), ann)
            ok = np.isfinite(s)
            for r in curve(g0["label"].to_numpy()[ok].astype(int), s[ok], thr):
                curves.append({"test_gene": gene, "scheme": "reference", "setting": "-", "model": "-",
                               "reference": name, **r})
    cv = pd.DataFrame(curves); cv.to_csv(f"{a.out}/sel_curves.csv", index=False)
    tb = pd.DataFrame(bins); tb.to_csv(f"{a.out}/sel_topbins.csv", index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    for gene in a.names:
        sub = cv[(cv["test_gene"] == gene) & cv["coverage"].isin([0.2, 0.5, 1.0])]
        sub = sub.assign(config=sub["scheme"] + "/" + sub["setting"] + "/" + sub["model"] + sub["reference"])
        tab = sub.pivot_table(index="config", columns="coverage", values="balanced_accuracy").round(3)
        s = f"\n=== {gene}: balanced accuracy at 20% / 50% / 100% coverage (confident calls first) ===\n{tab}"
        lines.append(s); print(s)
        for st in a.plot_setting:
            t2 = tb[(tb["test_gene"] == gene) & (tb["model"] == a.plot_model) & (tb["setting"] == st)]
            if len(t2):
                s = (f"\n=== {gene}: predicted vs observed LOF rate by confidence third "
                     f"({a.plot_model}, {st}) ===\n" +
                     t2[["scheme", "side", "bin", "n", "mean_pred_prob", "observed_lof_rate"]].round(3).to_string(index=False))
                lines.append(s); print(s)
            c2 = cv[(cv["test_gene"] == gene) & (cv["model"] == a.plot_model) & (cv["setting"] == st) &
                    cv["coverage"].isin([0.2, 0.5, 1.0])]
            if len(c2):
                s = (f"\n=== {gene}: fraction of retained variants called pathogenic, and PPV / NPV "
                     f"({a.plot_model}, {st}); 0 or 1 means the retained set is one-sided and balanced accuracy is "
                     f"fixed at 0.5 ===\n" +
                     c2[["scheme", "coverage", "frac_called_pathogenic", "ppv", "npv", "balanced_accuracy"]]
                     .round(3).to_string(index=False))
                lines.append(s); print(s)
        ref0 = cv[(cv["test_gene"] == gene) & (cv["reference"] != "") & cv["coverage"].isin([0.2, 0.5, 1.0])]
        s = (f"\n=== {gene}: reference scores, fraction called pathogenic / PPV / NPV ===\n" +
             ref0[["reference", "coverage", "frac_called_pathogenic", "ppv", "npv", "balanced_accuracy"]]
             .round(3).to_string(index=False))
        lines.append(s); print(s)
    open(f"{a.out}/sel_summary.txt", "w").write("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing; skipped figures"); return
    for gene in a.names:
      for st in a.plot_setting:
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        sub = cv[(cv["test_gene"] == gene) & (cv["model"] == a.plot_model) & (cv["setting"] == st)]
        for i, (sch, g) in enumerate(sub.groupby("scheme")):
            ax.plot(g["coverage"], g["balanced_accuracy"], marker="o", ms=3, lw=1.4, label=sch.replace("_", " "))
            if (gene, sch, st) in boots and i == 0:
                lo, hi = boots[(gene, sch, st)]
                ax.fill_between(COVS, lo, hi, alpha=0.15)
        ref = cv[(cv["test_gene"] == gene) & (cv["reference"] == "AlphaMissense")]
        ax.plot(ref["coverage"], ref["balanced_accuracy"], "k--", lw=1.2, label="AlphaMissense")
        ax.axhline(0.5, color="gray", lw=0.8, ls=":")
        ax.set_xlabel("Coverage (most confident first)"); ax.set_ylabel("Balanced accuracy")
        ax.set_title(f"{gene} functional labels ({a.plot_model}, {st})", fontsize=9)
        ax.legend(fontsize=6.5, frameon=False); fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(f"{a.out}/fig_selective_{gene}_{st}.{ext}", dpi=300)
        plt.close(fig)
    print(f"\nWrote results to {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--annotations", nargs="+", required=True)
    ap.add_argument("--out", default="results/selective")
    ap.add_argument("--cal", default="platt", choices=["raw", "platt", "isotonic"])
    ap.add_argument("--plot-model", default="lgbm")
    ap.add_argument("--plot-setting", nargs="+", default=["independent", "predictors"])
    ap.add_argument("--boot", type=int, default=300)
    a = ap.parse_args()
    assert len(a.preds) == len(a.names), "--names must match --preds"
    main(a)