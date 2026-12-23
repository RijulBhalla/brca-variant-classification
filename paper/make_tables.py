"""Builds the main results table (three target genes) from the saved paired-comparison tables.

Run from the project root:   python paper/make_tables.py [--setting predictors] [--model lgbm]
Reads   results/chek2_curve/chek2_paired.csv, results/findlay_curve/findlay_paired.csv, results/brca2_curve/brca2_paired.csv
Writes  paper/tables/table_main.tex
Each cell is the paired difference at n = the ClinVar base size (the middle paired size), with its 95% interval;
a dagger marks comparisons that meet the pre-specified rule (interval excludes 0 and the sign holds in every seed)."""
import argparse
import os

import pandas as pd

TARGETS = [("BRCA1", "findlay"), ("BRCA2", "brca2"), ("CHEK2", "chek2"), ("PALB2", "palb2")]
ROWS = [  # (label, comparison template, metric)
    ("Brier", "Func.-only $-$ A (ClinVar-only)", "only(n={n}) - A", "brier"),
    ("", "Func.-only $-$ A, base-rate corrected", "only(n={n}) - A+prior_shift", "brier"),
    ("", "Func.-only $-$ ClinVar + func.", "only(n={n}) - plain(n={n})", "brier"),
    ("ECE", "Func.-only $-$ A (ClinVar-only)", "only(n={n}) - A", "ece"),
    ("", "Func.-only $-$ A, base-rate corrected", "only(n={n}) - A+prior_shift", "ece"),
    ("", "Func.-only $-$ ClinVar + func.", "only(n={n}) - plain(n={n})", "ece"),
    ("AUPRC", "Func.-only $-$ A (ClinVar-only)", "only(n={n}) - A", "auprc"),
    ("", "Func.-only $-$ AlphaMissense", "only(n={n}) - AlphaMissense", "auprc"),
    ("", "ClinVar-only (A) $-$ AlphaMissense", "A - AlphaMissense", "auprc"),
]


def num(x):
    s = f"{x:.3f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def main(a):
    data, sizes = {}, {}
    for name, tag in TARGETS:
        P = pd.read_csv(f"{a.root}/results/{tag}_curve/{tag}_paired.csv")
        P = P[(P["setting"] == a.setting) & (P["model"] == a.model)]
        ns = sorted(n for n in P["n_sge"].unique() if n > 0)
        sizes[name] = ns[len(ns) // 2]
        data[name] = P
    lines = [r"\begin{table}[t]\centering\scriptsize", r"\setlength{\tabcolsep}{2pt}",
             r"\resizebox{\linewidth}{!}{\begin{tabular}{llcccc}\toprule",
             "Metric & Comparison & " + " & ".join(f"\\textit{{{n}}} ($n={sizes[n]}$)" for n, _ in TARGETS) + r"\\\midrule"]
    for i, (metric_lbl, cmp_lbl, tmpl, mt) in enumerate(ROWS):
        cells = []
        for name, _ in TARGETS:
            P, n = data[name], sizes[name]
            g = P[(P["comparison"] == tmpl.format(n=n)) & (P["metric"] == mt) &
                  (P["n_sge"] == (0 if tmpl.startswith("A ") else n))]
            if not len(g):
                cells.append("--"); continue
            r = g.iloc[0]
            dag = r"$^\dagger$" if bool(r.get("rule_met", False)) else ""
            cells.append(f"{num(r['diff'])} ({num(r['lo'])}, {num(r['hi'])}){dag}")
        if i in (3, 6):
            lines.append(r"\midrule")
        lines.append(f"{metric_lbl} & {cmp_lbl} & " + " & ".join(cells) + r"\\")
    lines += [r"\bottomrule\end{tabular}}",
              r"\caption{Paired differences (first minus second) with 95\% residue-clustered bootstrap intervals, for the named target, using $n$ functional labels from the other sets (equal to the number of ClinVar rows in A; ``Func.'' = functional labels). Lower is better for Brier and ECE, higher for AUPRC. $^\dagger$: the interval excludes 0 and the sign holds in all five training seeds.}\label{tab:main}",
              r"\end{table}"]
    os.makedirs(f"{a.root}/paper/tables", exist_ok=True)
    out = f"{a.root}/paper/tables/table_main.tex"
    open(out, "w").write("\n".join(lines) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--setting", default="predictors")
    ap.add_argument("--model", default="lgbm")
    main(ap.parse_args())