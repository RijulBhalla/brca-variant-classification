"""Table 1b: how ClinVar-trained models do inside ClinVar versus on each independent functional set.

Run from the project root:   python paper/make_external_table.py [--logo path/to/summary_table.csv]
Reads   results/<tag>_curve/<tag>_summary.csv and <tag>_reference.csv for tag in findlay (BRCA1), brca2, chek2
        the leave-one-gene-out table written by make_report.py (summary_table.csv); found automatically under results/
Writes  paper/tables/table_external.tex
Scheme A = trained on ClinVar labels of the other genes only (the target gene is never used)."""
import argparse
import glob
import os

import pandas as pd

TARGETS = [("BRCA1", "findlay"), ("BRCA2", "brca2"), ("CHEK2", "chek2"), ("PALB2", "palb2")]


def fmt(x, d=3):
    return "--" if pd.isna(x) else f"{x:.{d}f}"


def main(a):
    logo = None
    path = a.logo or next(iter(sorted(glob.glob(f"{a.root}/results/**/summary_table.csv", recursive=True))), None)
    if path and os.path.exists(path):
        L = pd.read_csv(path)
        logo = L[(L["split"] == "leave-one-gene-out") & (L["calibration"] == "platt")]
        print("in-ClinVar table:", path)
    else:
        print("no summary_table.csv found: in-ClinVar column left blank (use --logo)")
    rows, notes = [], []
    for name, tag in TARGETS:
        S = pd.read_csv(f"{a.root}/results/{tag}_curve/{tag}_summary.csv")
        S = S[(S["setting"] == a.setting) & (S["model"] == a.model) & (S["mode"] == "plain") & (S["n_sge"] == 0)].iloc[0]
        R = pd.read_csv(f"{a.root}/results/{tag}_curve/{tag}_reference.csv").iloc[0]
        vp = f"{a.root}/data/{tag}_variants.csv"
        n_all = len(pd.read_csv(vp)) if os.path.exists(vp) else int(R["n_test"])
        n_am = int(R["n_test"])
        if n_am != n_all:
            notes.append(f"AlphaMissense scores are missing for {n_all - n_am} {name} variants; its AUPRC is on the remaining {n_am:,}.")
        inc = "--"
        if logo is not None:
            g = logo[logo["heldout"].astype(str).str.upper() == name]
            if len(g):
                g = g.iloc[0]
                inc = fmt(g["auprc"], 2) + (r"$^\ast$" if g["n"] < 30 else "")
        sd = "" if pd.isna(S["auprc_sd"]) else f" $\\pm$ {S['auprc_sd']:.3f}"
        rows.append(f"\\textit{{{name}}} & {n_all:,} & {R['prevalence']:.3f} & {inc} & {S['auprc']:.3f}{sd} & "
                    f"{fmt(S['brier'])} & {fmt(S['ece'])} & {R['auprc']:.3f}\\\\")
    lines = [r"\begin{table}[t]\centering\small", r"\begin{tabular}{lrrcrrrr}\toprule",
             r"Target & $n$ & Prevalence & \multicolumn{1}{c}{ClinVar AUPRC} & \multicolumn{3}{c}{Functional set, ClinVar-only model (A)} & AlphaMissense\\",
             r" & & & (held-out gene) & AUPRC & Brier & ECE & AUPRC\\\midrule"] + rows + [
             r"\bottomrule\end{tabular}",
             r"\caption{ClinVar-trained models inside ClinVar and on independent functional data. ``ClinVar AUPRC'' is the leave-one-gene-out AUPRC on ClinVar labels of the target gene ($^\ast$: fewer than 30 labeled variants, unreliable). The A columns are the mean $\pm$ s.d. over five training seeds of the model trained on ClinVar labels of the other genes (predictors setting, LightGBM, Platt calibration)." + (" " + " ".join(notes) if notes else "") + r"}\label{tab:external}",
             r"\end{table}"]
    os.makedirs(f"{a.root}/paper/tables", exist_ok=True)
    out = f"{a.root}/paper/tables/table_external.tex"
    open(out, "w").write("\n".join(lines) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".")
    ap.add_argument("--logo", default=None)
    ap.add_argument("--setting", default="predictors")
    ap.add_argument("--model", default="lgbm")
    main(ap.parse_args())