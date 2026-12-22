"""Paper-ready figures and tables from every result CSV produced so far.

Usage:
  python src/make_figures.py --results results --out paper_figs

It walks the --results folder (any depth) and looks for these files by name; anything missing is skipped
with a message, so you can run it after each new experiment:
  ablation_summary.csv, published_summary.csv         (run_ablations.py)
  v2_summary.csv, v2_published.csv, v2_predictions.csv, recalibration_curve.csv   (research_v2.py, BRCA1 SGE)
  b2_summary.csv, b2_published.csv, b2_predictions.csv, b2_recalibration.csv      (eval_brca2.py, BRCA2 SGE)
  fa_groups.csv, fa_random.csv, fa_greedy.csv, fa_datasize.csv, fa_pca.csv         (feature_analysis.py)
If you ran several versions of the same file (for example brca2 and brca2_strong), pass the folder with
--results-b2 to pick which BRCA2 run feeds the figures; a second run can be added as a comparison with
--results-b2-alt (used for the label-strictness table/figure).

Writes into --out: fig_*.png (300 dpi) + fig_*.pdf (vector), and table_*.csv / .tex / .md.
Every figure uses the same colour-blind-safe palette (Okabe-Ito) and a fixed width of 7.0 in (two-column
spanning) or 3.4 in (single column) so you can drop them into the template without rescaling."""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAL = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "red": "#D55E00", "purple": "#CC79A7",
       "sky": "#56B4E9", "yellow": "#F0E442", "grey": "#777777", "black": "#222222"}
SETTING_LABEL = {"substitution": "Substitution only", "independent": "Independent (cons. + AF)",
                 "independent_noaf": "Independent, no AF", "predictors": "+ published predictors",
                 "independent_ctx": "Independent + sequence context", "predictors_ctx": "Predictors + context"}
SETTING_COLOR = {"substitution": PAL["grey"], "independent": PAL["blue"], "independent_noaf": PAL["sky"],
                 "predictors": PAL["red"], "independent_ctx": PAL["green"], "predictors_ctx": PAL["orange"]}
PUB_COLOR = {"AlphaMissense": PAL["purple"], "REVEL": PAL["orange"], "ESM1b": PAL["green"]}
GROUP_LABEL = {"substitution": "Subst.", "conservation": "Cons.", "allele_freq": "AF", "predictors": "Pred."}
FS_ORDER = ["substitution", "+conservation", "+allele_freq (independent)", "+predictors"]
FS_COLOR = dict(zip(FS_ORDER, [PAL["grey"], PAL["sky"], PAL["blue"], PAL["red"]]))
TARGET_LABEL = {"clinvar_logo": "ClinVar, leave-one-gene-out", "brca1_sge": "BRCA1 SGE (external)",
                "brca2_sge": "BRCA2 SGE (external)"}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight",
                     "font.family": "DejaVu Sans"})


# ----------------------------------------------------------------------------- helpers
def find(root, name):
    hits = []
    for d, _, fs in os.walk(root):
        if name in fs:
            hits.append(os.path.join(d, name))
    return sorted(hits, key=len)[0] if hits else None


class Ctx:
    def __init__(self, a):
        self.a = a
        os.makedirs(a.out, exist_ok=True)
        self.made = []

    def load(self, name, root=None):
        p = find(root or self.a.results, name)
        if p is None:
            print(f"  [skip] {name} not found under {root or self.a.results}")
            return None
        return pd.read_csv(p)

    def save_fig(self, fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(f"{self.a.out}/{name}.{ext}", dpi=300)
        plt.close(fig)
        self.made.append(name)
        print(f"  figure {name}")

    def save_table(self, df, name, caption="", float_fmt="{:.3f}"):
        df = df.copy()
        df.to_csv(f"{self.a.out}/{name}.csv", index=False)
        fmt = lambda v: "" if (isinstance(v, float) and np.isnan(v)) else (float_fmt.format(v) if isinstance(v, (float, np.floating)) else str(v))
        cells = [[fmt(v) for v in row] for row in df.itertuples(index=False)]
        head = [str(c) for c in df.columns]
        # markdown
        md = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
        md += ["| " + " | ".join(r) + " |" for r in cells]
        open(f"{self.a.out}/{name}.md", "w").write("\n".join(md) + "\n")
        # latex (booktabs); escape the characters that break LaTeX
        esc = lambda s: s.replace("\\", " ").replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")
        tex = ["\\begin{table}[t]", "\\centering", "\\small", f"\\caption{{{esc(caption)}}}",
               "\\begin{tabular}{" + "l" * 1 + "r" * (len(head) - 1) + "}", "\\toprule",
               " & ".join(esc(h) for h in head) + " \\\\", "\\midrule"]
        tex += [" & ".join(esc(c) for c in r) + " \\\\" for r in cells]
        tex += ["\\bottomrule", "\\end{tabular}", f"\\label{{tab:{name}}}", "\\end{table}"]
        open(f"{self.a.out}/{name}.tex", "w").write("\n".join(tex) + "\n")
        self.made.append(name)
        print(f"  table  {name}")


def ci_str(v, lo, hi):
    return f"{v:.3f} [{lo:.3f}, {hi:.3f}]" if pd.notna(lo) and pd.notna(hi) else f"{v:.3f}"


# ----------------------------------------------------------------------------- external-set helpers
def external_rows(summ, pub, kind):
    """Rows for our models (Platt, subset all, ClinVar-only training) and for the published tools."""
    if kind == "brca1":
        s = summ[(summ["condition"] == "clinvar") & (summ["calibration"] == "platt") & (summ["subset"] == "all")]
    else:
        s = summ[(summ["scheme"] == "A_clinvar_other_genes") & (summ["calibration"] == "platt")
                 & (summ["subset"] == "all")]
    return s, pub[pub["subset"] == "all"]


def fig_external(ctx, v2, v2p, b2, b2p):
    """Figure: AUPRC on the two external SGE sets - our feature settings vs published tools."""
    panels = []
    if v2 is not None and v2p is not None:
        panels.append(("BRCA1 (Findlay SGE)",) + external_rows(v2, v2p, "brca1"))
    if b2 is not None and b2p is not None:
        panels.append(("BRCA2 (Huang SGE)",) + external_rows(b2, b2p, "brca2"))
    if not panels:
        return
    model = ctx.a.model
    fig, axs = plt.subplots(1, len(panels), figsize=(3.5 * len(panels), 3.0), squeeze=False)
    for ax, (title, s, p) in zip(axs[0], panels):
        s = s[s["model"] == model]
        labels, vals, los, his, cols = [], [], [], [], []
        for st in ["substitution", "independent_noaf", "independent", "independent_ctx", "predictors", "predictors_ctx"]:
            r = s[s["setting"] == st]
            if r.empty:
                continue
            r = r.iloc[0]
            labels.append(SETTING_LABEL.get(st, st)); vals.append(r["auprc"]); cols.append(SETTING_COLOR.get(st, PAL["grey"]))
            los.append(r["auprc"] - r["auprc_lo"] if pd.notna(r.get("auprc_lo")) else 0)
            his.append(r["auprc_hi"] - r["auprc"] if pd.notna(r.get("auprc_hi")) else 0)
        for m in ("REVEL", "ESM1b", "AlphaMissense"):
            r = p[p["model"] == m]
            if r.empty:
                continue
            r = r.iloc[0]
            labels.append(m); vals.append(r["auprc"]); cols.append(PUB_COLOR[m])
            los.append(r["auprc"] - r["auprc_lo"]); his.append(r["auprc_hi"] - r["auprc"])
        yy = np.arange(len(vals))[::-1]
        ax.barh(yy, vals, xerr=[los, his], color=cols, height=0.65, error_kw={"lw": 0.8, "capsize": 2})
        prev = float((s if not s.empty else p)["prevalence"].iloc[0])
        ax.axvline(prev, color="k", ls="--", lw=0.8)
        ax.text(prev, len(vals) - 0.35, " no-skill", fontsize=6, va="bottom")
        ax.set_yticks(yy); ax.set_yticklabels(labels); ax.set_xlim(0, 1.02)
        ax.set_xlabel("AUPRC (95% bootstrap CI)"); ax.set_title(title)
    ctx.save_fig(fig, "fig_external_auprc")


def fig_reliability(ctx, v2pred, b2pred):
    """Reliability diagram: raw vs Platt, BRCA1 and BRCA2, independent setting (lr)."""
    sets = []
    if v2pred is not None:
        d = v2pred[(v2pred["condition"] == "clinvar") & (v2pred["setting"] == "independent") & (v2pred["model"] == ctx.a.model)]
        sets.append(("BRCA1 (Findlay SGE)", d))
    if b2pred is not None:
        d = b2pred[(b2pred["scheme"] == "A_clinvar_other_genes") & (b2pred["setting"] == "independent") & (b2pred["model"] == ctx.a.model)]
        sets.append(("BRCA2 (Huang SGE)", d))
    sets = [(t, d) for t, d in sets if len(d)]
    if not sets:
        return
    fig, axs = plt.subplots(1, len(sets), figsize=(3.3 * len(sets), 3.2), squeeze=False)
    bins = np.linspace(0, 1, 11)
    for ax, (title, d) in zip(axs[0], sets):
        d = d[d["repeat"] == 0]
        for col, lab, c in (("p_raw", "ClinVar-trained, uncalibrated", PAL["red"]), ("p_platt", "Platt (ClinVar validation)", PAL["blue"])):
            idx = np.clip(np.digitize(d[col], bins[1:-1]), 0, 9)
            x, yv, n = [], [], []
            for b in range(10):
                m = idx == b
                if m.sum() >= 5:
                    x.append(d.loc[m, col].mean()); yv.append(d.loc[m, "label"].mean()); n.append(m.sum())
            ax.plot(x, yv, "o-", color=c, ms=3, lw=1, label=lab)
        ax.plot([0, 1], [0, 1], color="k", lw=0.7, ls=":")
        ax.set_xlabel("Predicted probability of pathogenic"); ax.set_ylabel("Observed fraction (SGE loss-of-function)")
        ax.set_title(title); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.legend(loc="upper left", frameon=False)
    ctx.save_fig(fig, "fig_reliability")


def fig_recalibration(ctx, r1, r2):
    sets = []
    if r1 is not None:
        sets.append(("BRCA1", r1.assign(scheme="-")))
    if r2 is not None:
        sets.append(("BRCA2", r2[r2["scheme"] == "A_clinvar_other_genes"]))
    if not sets:
        return
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9))
    for name, d in sets:
        d = d[d["model"] == ctx.a.model]
        for st in ("independent", "independent_noaf", "predictors"):
            r = d[d["setting"] == st].sort_values("n_cal")
            if r.empty:
                continue
            for ax, met in zip(axs, ("ece", "brier")):
                ls = "-" if name == "BRCA1" else "--"
                x = r["n_cal"].to_numpy().astype(float); x[x == 0] = 1
                ax.plot(x, r[met], ls, color=SETTING_COLOR[st], lw=1.2, marker="o", ms=2.5,
                        label=f"{name}, {SETTING_LABEL[st]}")
                sd = r.get(met + "_sd")
                if sd is not None and sd.notna().any():
                    ax.fill_between(x, r[met] - sd, r[met] + sd, color=SETTING_COLOR[st], alpha=0.12, lw=0)
    for ax, met in zip(axs, ("ECE", "Brier score")):
        ax.set_xscale("log"); ax.set_xlabel("Local labels used to refit the Platt map (log; 1 = none)"); ax.set_ylabel(met)
    axs[0].legend(frameon=False, fontsize=6)
    ctx.save_fig(fig, "fig_recalibration")


def fig_ablation(ctx, abl, pub):
    if abl is None:
        return
    d = abl[abl["model"] == ctx.a.model] if "model" in abl else abl
    splits = [s for s in d["split"].unique()]
    order = ["substitution", "independent_noaf", "independent", "independent_gene", "independent_rare", "predictors"]
    order = [o for o in order if o in set(d["config"])]
    fig, axs = plt.subplots(1, len(splits), figsize=(3.6 * len(splits), 3.0), squeeze=False, sharey=True)
    for ax, sp in zip(axs[0], splits):
        t = d[d["split"] == sp].set_index("config").reindex(order)
        ax.bar(range(len(order)), t["auprc"], color=[SETTING_COLOR.get(o, PAL["grey"]) for o in order], width=0.7)
        if "prevalence" in t and t["prevalence"].notna().any():
            ax.axhline(t["prevalence"].dropna().iloc[0], color="k", ls="--", lw=0.8)
        ax.set_xticks(range(len(order))); ax.set_xticklabels([SETTING_LABEL.get(o, o) for o in order], rotation=40, ha="right")
        ax.set_title(sp.replace("-", " ")); ax.set_ylim(0, 1.02)
    axs[0][0].set_ylabel("Pooled AUPRC (Platt)")
    ctx.save_fig(fig, "fig_ablation")


# ----------------------------------------------------------------------------- feature-count figures
def fig_feature_groups(ctx, fg):
    if fg is None:
        return
    d = fg[fg["model"] == ctx.a.model]
    targets = [t for t in TARGET_LABEL if t in set(d["target"])]
    d = d.copy()
    d["label"] = d["groups"].map(lambda s: "+".join(GROUP_LABEL[g] for g in s.split("+")))
    order = d[d["target"] == targets[-1]].sort_values("auprc")["label"].tolist()
    fig, axs = plt.subplots(1, len(targets), figsize=(2.4 * len(targets) + 1.2, 4.0), sharey=True, squeeze=False)
    for ax, t in zip(axs[0], targets):
        r = d[d["target"] == t].set_index("label").reindex(order)
        yy = np.arange(len(order))
        colors = [PAL["red"] if "Pred." in l else PAL["blue"] for l in order]
        ax.barh(yy, r["auprc"], color=colors, height=0.7)
        if "prevalence" in r and r["prevalence"].notna().any():
            ax.axvline(r["prevalence"].dropna().iloc[0], color="k", ls="--", lw=0.8)
        ax.set_yticks(yy)
        ax.set_yticklabels([f"{l}  ({int(n)})" for l, n in zip(order, r["n_features"])])
        ax.set_xlim(0, 1.02); ax.set_title(TARGET_LABEL[t], fontsize=7); ax.set_xlabel("AUPRC (Platt)")
    ctx.save_fig(fig, "fig_feature_groups")


def fig_feature_count(ctx, rnd, greedy, pca):
    panels = [x for x in (rnd, greedy, pca) if x is not None]
    if not panels:
        return
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.8))
    tcol = {"clinvar_logo": PAL["grey"], "brca1_sge": PAL["blue"], "brca2_sge": PAL["red"]}
    if rnd is not None:
        for t, c in tcol.items():
            r = rnd[rnd["target"] == t]
            if r.empty:
                continue
            g = r.groupby("k")["auprc"]
            m, lo, hi = g.mean(), g.quantile(0.1), g.quantile(0.9)
            axs[0].plot(m.index, m.values, "-o", ms=2.5, lw=1.2, color=c, label=TARGET_LABEL[t])
            axs[0].fill_between(m.index, lo, hi, color=c, alpha=0.15, lw=0)
        axs[0].set_xscale("log"); axs[0].set_xlabel("Random features used (k)"); axs[0].set_ylabel("AUPRC")
        axs[0].set_title("Random subsets (mean, 10-90%)")
        axs[0].legend(frameon=False, fontsize=6)
    if greedy is not None:
        for t, c in tcol.items():
            if t in greedy:
                axs[1].plot(greedy["step"], greedy[t], marker="o", ms=2.5, lw=1.2, color=c,
                            ls="--" if t == "clinvar_logo" else "-")
        axs[1].set_xlabel("Features added (greedy)"); axs[1].set_title("Forward selection")
    if pca is not None:
        for t, c in tcol.items():
            r = pca[pca["target"] == t].sort_values("k_components")
            if len(r):
                axs[2].plot(r["k_components"], r["auprc"], "-o", ms=2.5, lw=1.2, color=c)
        axs[2].set_xscale("log"); axs[2].set_xlabel("PCA components"); axs[2].set_title("Dimensionality (PCA + LR)")
    for ax in axs:
        ax.set_ylim(0, 1.02)
    ctx.save_fig(fig, "fig_feature_count")


def fig_data_vs_features(ctx, ds):
    if ds is None:
        return
    targets = [t for t in TARGET_LABEL if t in set(ds["target"])]
    fig, axs = plt.subplots(1, len(targets), figsize=(2.4 * len(targets) + 1.6, 2.8), sharey=True, squeeze=False)
    for ax, t in zip(axs[0], targets):
        for fs in FS_ORDER:
            r = ds[(ds["target"] == t) & (ds["feature_set"] == fs)]
            if r.empty:
                continue
            g = r.groupby("frac")["auprc"]
            m, sd = g.mean(), g.std().fillna(0)
            ax.plot(m.index, m.values, "-o", ms=2.5, lw=1.2, color=FS_COLOR[fs], label=f"{fs} ({int(r['n_features'].iloc[0])})")
            ax.fill_between(m.index, m - sd, m + sd, color=FS_COLOR[fs], alpha=0.15, lw=0)
        ax.set_xscale("log"); ax.set_xlabel("Fraction of ClinVar training labels"); ax.set_title(TARGET_LABEL[t], fontsize=7)
    axs[0][0].set_ylabel("AUPRC")
    fig.legend(*axs[0][-1].get_legend_handles_labels(), frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout(rect=(0, 0, 0.82, 1))
    ctx.save_fig(fig, "fig_data_vs_features")


# ----------------------------------------------------------------------------- tables
def table_external(ctx, v2, v2p, b2, b2p):
    rows = []
    for gene, summ, pub, kind in (("BRCA1", v2, v2p, "brca1"), ("BRCA2", b2, b2p, "brca2")):
        if summ is None or pub is None:
            continue
        s, p = external_rows(summ, pub, kind)
        for st in ["substitution", "independent_noaf", "independent", "independent_ctx", "predictors", "predictors_ctx"]:
            for m in ("lr", "lgbm"):
                r = s[(s["setting"] == st) & (s["model"] == m)]
                if r.empty:
                    continue
                r = r.iloc[0]
                rows.append({"Test gene": gene, "Model": f"{SETTING_LABEL.get(st, st)} ({m})",
                             "n": int(r["n"]), "AUPRC [95% CI]": ci_str(r["auprc"], r.get("auprc_lo"), r.get("auprc_hi")),
                             "AUROC": r["auroc"], "Brier": r["brier"], "ECE": r["ece"]})
        for m in ("AlphaMissense", "REVEL", "ESM1b"):
            r = p[p["model"] == m]
            if r.empty:
                continue
            r = r.iloc[0]
            rows.append({"Test gene": gene, "Model": m + " (published)", "n": int(r["n"]),
                         "AUPRC [95% CI]": ci_str(r["auprc"], r["auprc_lo"], r["auprc_hi"]), "AUROC": r["auroc"],
                         "Brier": np.nan, "ECE": np.nan})
    if rows:
        ctx.save_table(pd.DataFrame(rows), "table_external",
                       "Performance on independent saturation-genome-editing labels (ClinVar-trained models, Platt-calibrated; AUPRC with bootstrap CI).")


def table_feature_groups(ctx, fg):
    if fg is None:
        return
    d = fg[fg["model"] == ctx.a.model].copy()
    d["Feature groups"] = d["groups"].map(lambda s: " + ".join(GROUP_LABEL[g] for g in s.split("+")))
    wide = d.pivot_table(index=["Feature groups", "n_features"], columns="target", values="auprc").reset_index()
    wide = wide.rename(columns={**TARGET_LABEL, "n_features": "# features"})
    cols = ["Feature groups", "# features"] + [TARGET_LABEL[t] for t in TARGET_LABEL if TARGET_LABEL[t] in wide.columns]
    wide = wide[cols].sort_values(cols[-1])
    wide["# features"] = wide["# features"].astype(int)
    ctx.save_table(wide, "table_feature_groups", "AUPRC for every combination of feature groups (logistic regression, Platt-calibrated).")


def table_greedy(ctx, gr):
    if gr is None:
        return
    t = gr.rename(columns={"step": "Step", "added": "Feature added", "group": "Group", **TARGET_LABEL})
    ctx.save_table(t, "table_greedy", "Greedy forward selection (chosen to maximise ClinVar leave-one-gene-out AUPRC); external scores are not used for selection.")


def table_strictness(ctx, b2, b2_alt):
    if b2 is None or b2_alt is None:
        return
    rows = []
    for tag, d in ((ctx.a.label_name, b2), (ctx.a.label_name_alt, b2_alt)):
        s = d[(d["scheme"] == "A_clinvar_other_genes") & (d["calibration"] == "platt") & (d["model"] == ctx.a.model)]
        for _, r in s.iterrows():
            rows.append({"BRCA2 labels": tag, "Setting": SETTING_LABEL.get(r["setting"], r["setting"]), "n": int(r["n"]),
                         "Prevalence": r["prevalence"], "AUPRC [95% CI]": ci_str(r["auprc"], r.get("auprc_lo"), r.get("auprc_hi")),
                         "AUROC": r["auroc"], "ECE": r["ece"]})
    if rows:
        ctx.save_table(pd.DataFrame(rows), "table_label_strictness", "BRCA2 external test with all functional classes versus strong-evidence classes only.")


def main(a):
    ctx = Ctx(a)
    print("loading results")
    abl = ctx.load("ablation_summary.csv")
    pub_abl = ctx.load("published_summary.csv")
    v2, v2p = ctx.load("v2_summary.csv"), ctx.load("v2_published.csv")
    v2pred, r1 = ctx.load("v2_predictions.csv"), ctx.load("recalibration_curve.csv")
    r2root = a.results_b2 or a.results
    b2, b2p = ctx.load("b2_summary.csv", r2root), ctx.load("b2_published.csv", r2root)
    b2pred, r2 = ctx.load("b2_predictions.csv", r2root), ctx.load("b2_recalibration.csv", r2root)
    b2_alt = ctx.load("b2_summary.csv", a.results_b2_alt) if a.results_b2_alt else None
    fg, rnd = ctx.load("fa_groups.csv"), ctx.load("fa_random.csv")
    gr, ds, pca = ctx.load("fa_greedy.csv"), ctx.load("fa_datasize.csv"), ctx.load("fa_pca.csv")

    print("figures")
    fig_ablation(ctx, abl, pub_abl)
    fig_external(ctx, v2, v2p, b2, b2p)
    fig_reliability(ctx, v2pred, b2pred)
    fig_recalibration(ctx, r1, r2)
    fig_feature_groups(ctx, fg)
    fig_feature_count(ctx, rnd, gr, pca)
    fig_data_vs_features(ctx, ds)
    print("tables")
    table_external(ctx, v2, v2p, b2, b2p)
    table_feature_groups(ctx, fg)
    table_greedy(ctx, gr)
    table_strictness(ctx, b2, b2_alt)
    print(f"\nDone: {len(ctx.made)} items in {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="paper_figs")
    ap.add_argument("--model", default="lr", help="model shown in the figures (lr or lgbm)")
    ap.add_argument("--results-b2", help="folder with the BRCA2 run to plot (default: found under --results)")
    ap.add_argument("--results-b2-alt", help="second BRCA2 run (e.g. strict labels) for the label-strictness table")
    ap.add_argument("--label-name", default="all functional classes")
    ap.add_argument("--label-name-alt", default="strong evidence only")
    main(ap.parse_args())