"""Turn the run_baseline.py outputs into readable tables and figures.
Usage: python src/make_report.py --results real/results
Writes into the same folder: summary_table.csv, fig_auprc_by_gene.png,
fig_reliability.png, fig_selective.png, and prints the main table."""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate import all_metrics, bootstrap_ci, reliability_table, selective_curve

MIN_N = 30 # folds smaller than this are flagged: their metrics are not reliable
KINDS = ["raw", "platt", "isotonic"]


def main(res):
    m = pd.read_csv(f"{res}/baseline_metrics.csv")
    p = pd.read_csv(f"{res}/baseline_predictions.csv")

    # AUPRC only means something relative to the share of positives (the no-skill level)
    m["prevalence"] = m["n_pathogenic"] / m["n"]
    m["auprc_minus_prevalence"] = m["auprc"] - m["prevalence"]
    m["small_n_flag"] = np.where(m["n"] < MIN_N, "n<%d: unreliable" % MIN_N, "")

    # Pooled predictions per split type (all folds together)
    pooled = []
    for split, g in p.groupby("split"):
        for k in KINDS:
            y, q = g["label"].to_numpy(), g[f"p_{k}"].to_numpy()
            lo, hi = bootstrap_ci(y, q, "auprc")
            pooled.append({"split": split, "heldout": "POOLED", "calibration": k,
                           "auprc_lo": lo, "auprc_hi": hi, **all_metrics(y, q),
                           "prevalence": y.mean()})
    pooled = pd.DataFrame(pooled)
    pooled["auprc_minus_prevalence"] = pooled["auprc"] - pooled["prevalence"]
    table = pd.concat([m, pooled], ignore_index=True)
    table.round(3).to_csv(f"{res}/summary_table.csv", index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", None)
    show = ["split", "heldout", "n", "n_pathogenic", "prevalence", "auprc", "auprc_lo", "auprc_hi",
            "auprc_minus_prevalence", "auroc", "brier", "ece", "small_n_flag"]
    print("\n=== Platt-calibrated results (full table with all calibration types: summary_table.csv) ===")
    print(table[table["calibration"] == "platt"][show].round(3).to_string(index=False))

    # Figure 1: AUPRC per held-out gene with bootstrap CI and the no-skill line
    lo = m[(m["split"] == "leave-one-gene-out") & (m["calibration"] == "platt")]
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(lo))
    err = np.vstack([lo["auprc"] - lo["auprc_lo"], lo["auprc_hi"] - lo["auprc"]]).clip(min=0)
    colors = ["lightgray" if n < MIN_N else "tab:blue" for n in lo["n"]]
    ax.bar(x, lo["auprc"], yerr=err, capsize=4, color=colors)
    ax.scatter(x, lo["prevalence"], color="red", zorder=3, label="no-skill (prevalence)")
    ax.set_xticks(x); ax.set_xticklabels([f"{h}\n(n={n})" for h, n in zip(lo["heldout"], lo["n"])])
    ax.set_ylabel("AUPRC"); ax.set_ylim(0, 1.05); ax.legend()
    ax.set_title(f"Leave-one-gene-out AUPRC (gray: n<{MIN_N}, unreliable)")
    fig.tight_layout(); fig.savefig(f"{res}/fig_auprc_by_gene.png", dpi=150); plt.close(fig)

    # Figure 2: reliability diagram, pooled leave-one-gene-out, for each calibration type
    g = p[p["split"] == "leave-one-gene-out"]
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    for k in KINDS:
        t = reliability_table(g["label"], g[f"p_{k}"])
        ax.plot(t[:, 0], t[:, 1], marker="o", label=k)
    ax.set_xlabel("mean predicted probability"); ax.set_ylabel("observed fraction pathogenic")
    ax.set_title("Reliability (pooled leave-one-gene-out)"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{res}/fig_reliability.png", dpi=150); plt.close(fig)

    # Figure 3: accuracy vs coverage (selective prediction)
    fig, ax = plt.subplots(figsize=(5, 4))
    for k in KINDS:
        c = selective_curve(g["label"], g[f"p_{k}"])
        ax.plot(c[:, 0], c[:, 1], marker="o", ms=3, label=k)
    ax.set_xlabel("fraction of variants classified (most confident first)"); ax.set_ylabel("accuracy")
    ax.set_title("Selective prediction (pooled leave-one-gene-out)"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{res}/fig_selective.png", dpi=150); plt.close(fig)
    print(f"\nWrote summary_table.csv and 3 figures to {res}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    main(ap.parse_args().results)