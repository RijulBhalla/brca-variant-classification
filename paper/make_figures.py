"""Builds the three paper figures from the saved result tables (no models are retrained).

Run from the project root:
  python paper/make_figures.py [--setting predictors] [--model lgbm] [--n N]

Reads   results/chek2_curve/chek2_summary.csv, chek2_paired.csv, chek2_reference.csv
        results/chek2/chek2_predictions.csv                      (needed for Figure 3 only)
Writes  paper/figures/fig1_curve.pdf, fig2_paired.pdf, fig3_calibration.pdf (+ .png)

Fig 1  Brier and AUPRC versus the number of functional labels (functional-only vs ClinVar + functional).
Fig 2  Paired differences with 95% residue-clustered intervals at n = the ClinVar base size.
Fig 3  Reliability diagram: ClinVar-only (A) vs ClinVar + functional labels from BRCA1/2."""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 8, "legend.fontsize": 7, "pdf.fonttype": 42})
COL = {"A": "#6b6b6b", "only": "#1b6ca8", "plain": "#d1603d"}


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}/{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", f"{out}/{name}.pdf")


def fig_curve(a, out):
    S = pd.read_csv(f"{a.root}/results/chek2_curve/chek2_summary.csv")
    S = S[(S["setting"] == a.setting) & (S["model"] == a.model)]
    ref = pd.read_csv(f"{a.root}/results/chek2_curve/chek2_reference.csv")["auprc"].iloc[0]
    A = S[(S["mode"] == "plain") & (S["n_sge"] == 0)].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
    for ax, col, lab in zip(axes, ("brier", "auprc"), ("Brier score (lower is better)", "AUPRC")):
        for mode, name in (("plain", "ClinVar + functional labels"), ("only", "Functional labels only")):
            g = S[(S["mode"] == mode) & (S["n_sge"] > 0) & ~S["n_sge"].isin(a.drop_n)].sort_values("n_sge")
            if mode == "only":
                g = g[g["n_sge"] >= a.min_only]  # a handful of labels gives a constant prediction
            sd = g[f"{col}_sd"].fillna(0)
            ax.plot(g["n_sge"], g[col], marker="o", ms=2.5, lw=1.2, color=COL[mode], label=name)
            ax.fill_between(g["n_sge"], g[col] - sd, g[col] + sd, color=COL[mode], alpha=0.15, lw=0)
        ax.axhline(A[col], color=COL["A"], ls="--", lw=1, label="ClinVar only (A)")
        if col == "auprc":
            ax.axhline(ref, color="k", ls=":", lw=1, label="AlphaMissense")
        ax.set_xscale("log"); ax.set_xlabel("Functional labels from other genes (n)"); ax.set_ylabel(lab)
        ax.margins(y=0.12)
    h, l = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh); l.append(ll)
    fig.legend(h, l, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(); save(fig, out, "fig1_curve")


def fig_paired(a, out):
    P = pd.read_csv(f"{a.root}/results/chek2_curve/chek2_paired.csv")
    P = P[(P["setting"] == a.setting) & (P["model"] == a.model)]
    ns = sorted(n for n in P["n_sge"].unique() if n > 0)
    n = a.n or ns[len(ns) // 2]
    rows = [("Minus ClinVar-only (A)", f"only(n={n}) - A"),
            ("Minus A, base rate corrected", f"only(n={n}) - A+prior_shift"),
            ("Minus ClinVar + functional, same n", f"only(n={n}) - plain(n={n})"),
            ("Minus AlphaMissense", f"only(n={n}) - AlphaMissense")]
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.2), sharey=True, gridspec_kw={"wspace": 0.3})
    for ax, mt, ttl in zip(axes, ("brier", "ece", "auprc"),
                           ("Brier (lower is better)", "ECE (lower is better)", "AUPRC (higher is better)")):
        for i, (_, cmp_) in enumerate(rows):
            g = P[(P["comparison"] == cmp_) & (P["metric"] == mt) & (P["n_sge"] == n)]
            if not len(g):
                continue
            g = g.iloc[0]
            ax.errorbar(g["diff"], -i, xerr=[[g["diff"] - g["lo"]], [g["hi"] - g["diff"]]], fmt="o", ms=3,
                        color=COL["only"], capsize=2, lw=1.1)
        ax.axvline(0, color="k", lw=0.7); ax.set_title(ttl); ax.set_xlabel("Paired difference")
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    axes[0].set_yticks(-np.arange(len(rows))); axes[0].set_yticklabels([r[0] for r in rows])
    fig.suptitle(f"Functional-only training ({n} labels) on CHEK2; 95% residue-clustered bootstrap", fontsize=8, y=1.03)
    save(fig, out, "fig2_paired")


def fig_calibration(a, out):
    path = f"{a.root}/results/chek2/chek2_predictions.csv"
    if not os.path.exists(path):
        print("skipped Figure 3: needs", path); return
    D = pd.read_csv(path, usecols=["repeat", "scheme", "setting", "model", "variant_key", "label", "p_platt"])
    D = D[(D["setting"] == a.setting) & (D["model"] == a.model)]
    fig, ax = plt.subplots(figsize=(3.2, 3.3))
    ax.plot([0, 1], [0, 1], color="k", lw=0.7, ls=":")
    for sch, lab, c in (("A_clinvar_other_genes", "ClinVar only (A)", COL["A"]),
                        ("B_plus_all", "ClinVar + BRCA1/2 functional labels", COL["plain"])):
        g = D[D["scheme"] == sch]
        if not len(g):
            continue
        bins = np.quantile(g["p_platt"], np.linspace(0, 1, 11)); bins[-1] += 1e-9
        idx = np.clip(np.digitize(g["p_platt"], bins) - 1, 0, 9)
        x = g.groupby(idx)["p_platt"].mean(); y = g.groupby(idx)["label"].mean()
        ece = float((g.groupby(idx).apply(lambda t: abs(t["p_platt"].mean() - t["label"].mean()) * len(t),
                                          include_groups=False).sum()) / len(g))
        ax.plot(x, y, marker="o", ms=3, lw=1.2, color=c, label=f"{lab} (ECE {ece:.2f})")
    ax.set_xlabel("Predicted probability of loss of function"); ax.set_ylabel("Observed fraction")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=6.5)
    fig.tight_layout(); save(fig, out, "fig3_calibration")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--setting", default="predictors")
    ap.add_argument("--model", default="lgbm")
    ap.add_argument("--n", type=int, default=None, help="functional-label count for Figure 2 (default: the middle paired size)")
    ap.add_argument("--drop-n", type=int, nargs="*", default=[800],
                    help="grid sizes left out of Figure 1 because they sit next to the ClinVar-base size (default 800)")
    ap.add_argument("--min-only", type=int, default=100, help="smallest n shown for functional-only training")
    a = ap.parse_args()
    out = f"{a.root}/paper/figures"
    os.makedirs(out, exist_ok=True)
    fig_curve(a, out); fig_paired(a, out); fig_calibration(a, out)