"""Research round 2: why does performance drop outside ClinVar, and how much can in-domain
functional data (BRCA1 saturation genome editing, SGE) fix it?

Usage:
  python src/research_v2.py --labeled data/labeled.csv --vus data/vus.csv --annotations data/annotations.csv ^
      --findlay data/findlay_variants.csv --findlay-annotations data/annotations_findlay.csv ^
      --out results/v2 [--models lr,lgbm] [--settings independent,independent_noaf,predictors] ^
      [--repeats 3] [--fracs 0.1,0.25,0.5,1.0] [--no-tune]

Design (all evaluation is on SGE variants held out BY PROTEIN REGION):
  * SGE variants are split into 5 folds with StratifiedGroupKFold; groups = gene + 50-residue bin.
  * For each test fold, training data are drawn from three sources:
        clinvar : the 801 ClinVar labels, minus every BRCA1 variant in a test-fold region
        sge     : the SGE variants in the other folds
        both    : clinvar + a fraction (--fracs) of the other SGE folds  (a learning curve)
    so the 'clinvar' condition is the external test of the report, but region-held-out.
  * Feature settings: independent (substitution+conservation+AF), independent_noaf, predictors
    (independent + REVEL/AlphaMissense/ESM1b as inputs, i.e. stacking), substitution.
  * *_ctx settings add label-free sequence-context features (window means of conservation, and of
    AlphaMissense for predictors_ctx, over +-3 and +-10 residues) to test whether missing protein
    context, not missing training data, explains the gap to published tools.
  * Published predictors are scored directly on the same variants; paired bootstrap tests the
    difference in AUPRC between each configuration and AlphaMissense.
Outputs (CSV under --out):
  v2_predictions.csv, v2_summary.csv  one row per (condition, fraction, setting, model, calibration, subset)
  v2_strata.csv     clinvar-only model by ClinVar status of the SGE variant (labeled / VUS / absent)
  v2_published.csv  REVEL / AlphaMissense / ESM1b on the same subsets
  v2_vs_alphamissense.csv  paired bootstrap difference in AUPRC (ours - AlphaMissense), Platt rows only"""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

from evaluate import all_metrics, bootstrap_ci, selective_curve
from fetch_dbnsfp import CONSERVATION_COLS
from modeling import KINDS, build_features, fit_predict, load_annotations
from splits import region_groups

PRED = {"REVEL": "REVEL_score", "AlphaMissense": "AlphaMissense_score", "ESM1b": "ESM1b_score"}
COLS = ["variant_key", "gene", "pos", "ref_aa", "alt_aa", "label"]
SETTINGS = {                       # name -> (build_features setting, use_af)
    "substitution": ("substitution", True),
    "independent": ("independent", True),
    "independent_noaf": ("independent", False),
    "predictors": ("predictors", True),
    "independent_ctx": ("independent", True),     # + sequence-neighbourhood means of conservation (no labels used)
    "predictors_ctx": ("predictors", True),       # + neighbourhood means of conservation and AlphaMissense
}
CTX_KS = (3, 10)


def context_features(comb, pool, ann, cols, ks=CTX_KS):
    """Label-free sequence-context features: for each variant, the mean of each annotation column over
    all annotated variants (any label status, incl. VUS) at residues pos-k..pos+k of the same gene.
    Per-position means are averaged with equal weight per residue, so denser sampling (SGE tests every
    change at a position) does not change the feature's scale. NaN where the window has no variants."""
    A = pool[["variant_key", "gene", "pos"]].merge(ann[["variant_key"] + cols], on="variant_key", how="left")
    out = pd.DataFrame(index=comb.index)
    for gene, g in A.groupby("gene"):
        m = comb["gene"].to_numpy() == gene
        if not m.any():
            continue
        L = int(max(g["pos"].max(), comb.loc[m, "pos"].max())) + 25
        for c in cols:
            pm = (g.groupby(g["pos"].astype(int))[c].mean()).reindex(range(L))
            val = pm.to_numpy(float)
            ok = np.isfinite(val).astype(float)
            cs = np.concatenate([[0], np.cumsum(np.where(ok > 0, val, 0.0))])
            cn = np.concatenate([[0], np.cumsum(ok)])
            pos = comb.loc[m, "pos"].to_numpy(int)
            for k in ks:
                lo, hi = np.clip(pos - k, 0, L), np.clip(pos + k + 1, 0, L)
                n = cn[hi] - cn[lo]
                with np.errstate(invalid="ignore", divide="ignore"):
                    out.loc[m, f"ctx{k}_{c}"] = np.where(n > 0, (cs[hi] - cs[lo]) / n, np.nan)
    out.columns = [__import__("re").sub(r"[^0-9A-Za-z_]", "_", c) for c in out.columns]
    return out


def pub_score(name, keys, ann):
    s = pd.Series(keys).map(ann[PRED[name]]).to_numpy(float)
    return -s if name == "ESM1b" else s


def subsample_groups(idx, groups, frac, rng):
    if frac >= 1.0:
        return idx
    ug = np.unique(groups[idx])
    keep = set(rng.choice(ug, size=max(1, int(round(len(ug) * frac))), replace=False))
    return idx[np.array([g in keep for g in groups[idx]])]


def paired_boot(y, p1, p2, n_boot=500, seed=0):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            d.append(average_precision_score(y[i], p1[i]) - average_precision_score(y[i], p2[i]))
    d = np.array(d)
    return float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975)), float(np.mean(d > 0))


def main(a):
    os.makedirs(a.out, exist_ok=True)
    lab = pd.read_csv(a.labeled)[COLS]
    fl = pd.read_csv(a.findlay)[COLS + ["in_clinvar_labeled"]]
    vus = set(pd.read_csv(a.vus)["variant_key"])
    comb = pd.concat([lab.assign(source="clinvar"), fl[COLS].assign(source="sge")], ignore_index=True)
    ann = load_annotations([a.annotations, a.findlay_annotations])
    ann_i = ann.set_index("variant_key")
    y = comb["label"].to_numpy().astype(int)
    groups = region_groups(comb)
    is_cv = (comb["source"] == "clinvar").to_numpy()
    is_brca1 = (comb["gene"] == "BRCA1").to_numpy()
    keys = comb["variant_key"].to_numpy()
    sge_pos = np.where(~is_cv)[0]
    in_cv_lab = pd.Series(keys[sge_pos]).isin(set(lab["variant_key"])).to_numpy()
    status = np.where(in_cv_lab, "ClinVar labeled", np.where(pd.Series(keys[sge_pos]).isin(vus), "ClinVar VUS", "not in ClinVar"))
    print(f"SGE variants {len(sge_pos)} ({y[sge_pos].sum()} LOF); ClinVar labeled {len(lab)}; "
          f"SGE status: {pd.Series(status).value_counts().to_dict()}")

    conds = [("clinvar", 0.0)] + [("both", f) for f in a.fracs] + [("sge", 1.0)]
    settings = a.settings
    models = a.models
    Xs = {s: build_features(comb, ann, SETTINGS[s][0], include_position=False, use_af=SETTINGS[s][1]) for s in settings}
    if any(s.endswith("_ctx") for s in settings):
        vus_tab = pd.read_csv(a.vus)
        pool = pd.concat([t[["variant_key", "gene", "pos"]] for t in (lab, vus_tab, fl) if "pos" in t.columns],
                         ignore_index=True).drop_duplicates("variant_key")
        cons = [c for c in CONSERVATION_COLS if c in ann.columns]
        for s in settings:
            if s.endswith("_ctx"):
                cols = cons + (["AlphaMissense_score"] if s.startswith("predictors") else [])
                Xs[s] = pd.concat([Xs[s], context_features(comb, pool, ann, cols)], axis=1)
                print(f"{s}: {Xs[s].shape[1]} features ({Xs[s].shape[1] - len(cols) * len(CTX_KS)} base + context)")

    recs = []
    for rep in range(a.repeats):
        rng = np.random.default_rng(100 + rep)
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=rep)
        folds = list(sgkf.split(np.zeros(len(sge_pos)), y[sge_pos], groups[sge_pos]))
        for k, (_, te_local) in enumerate(folds):
            te = sge_pos[te_local]
            test_groups = set(groups[te])
            other_sge = sge_pos[np.setdiff1d(np.arange(len(sge_pos)), te_local)]
            cv_pool = np.where(is_cv & ~(is_brca1 & np.isin(groups, list(test_groups))))[0]
            for cond, frac in conds:
                if cond == "clinvar":
                    tr = cv_pool
                else:
                    s_tr = subsample_groups(other_sge, groups, frac, rng)
                    tr = s_tr if cond == "sge" else np.concatenate([cv_pool, s_tr])
                if len(np.unique(y[tr])) < 2:
                    continue
                for s in settings:
                    for m in models:
                        P, params = fit_predict(Xs[s], y, groups, tr, te, kind=m, inner_groups=groups,
                                                seed=rep, tune_models=not a.no_tune)
                        df = pd.DataFrame({"repeat": rep, "fold": k, "condition": cond, "frac": frac,
                                           "setting": s, "model": m, "n_train": len(tr),
                                           "variant_key": keys[te], "label": y[te],
                                           "status": status[te_local], **{f"p_{c}": P[c] for c in KINDS}})
                        recs.append(df)
            print(f"repeat {rep} fold {k} done", flush=True)
    pred = pd.concat(recs, ignore_index=True)
    pred.to_csv(f"{a.out}/v2_predictions.csv", index=False)

    # ---- summary metrics per configuration (pooled over folds, per repeat; mean over repeats)
    rows = []
    cfg = ["condition", "frac", "setting", "model"]
    for keyc, g in pred.groupby(cfg):
        for subset in ("all", "not_in_clinvar_labeled"):
            gg = g if subset == "all" else g[g["status"] != "ClinVar labeled"]
            for cal in KINDS:
                per = []
                for rep, r in gg.groupby("repeat"):
                    per.append(all_metrics(r["label"].to_numpy(), r[f"p_{cal}"].to_numpy()))
                mean = {k: float(np.nanmean([d[k] for d in per])) for k in ("auprc", "auroc", "brier", "ece", "mcc")}
                r0 = gg[gg["repeat"] == 0]
                lo, hi = (bootstrap_ci(r0["label"].to_numpy(), r0[f"p_{cal}"].to_numpy(), "auprc")
                          if cal == "platt" else (np.nan, np.nan))     # CIs only for the Platt rows (speed)
                sel = selective_curve(r0["label"].to_numpy(), r0[f"p_{cal}"].to_numpy(), n_points=10)
                rows.append({**dict(zip(cfg, keyc)), "subset": subset, "calibration": cal, "n": len(r0),
                             "prevalence": float(r0["label"].mean()), "n_train": int(g["n_train"].mean()),
                             **mean, "auprc_lo": lo, "auprc_hi": hi,
                             "acc_at_50pct_coverage": float(sel[sel[:, 0] >= 0.5][0, 1])})
    summ = pd.DataFrame(rows)
    summ.to_csv(f"{a.out}/v2_summary.csv", index=False)

    # ---- published tools on the same variants
    p0 = pred[(pred["repeat"] == 0) & (pred["condition"] == "clinvar") & (pred["setting"] == settings[0]) &
              (pred["model"] == models[0])]
    prow = []
    for subset in ("all", "not_in_clinvar_labeled"):
        g = p0 if subset == "all" else p0[p0["status"] != "ClinVar labeled"]
        for name in PRED:
            sc = pub_score(name, g["variant_key"].to_numpy(), ann_i)
            ok = np.isfinite(sc)
            yy = g["label"].to_numpy()[ok]
            r = pd.Series(sc[ok]).rank(pct=True).to_numpy()
            lo, hi = bootstrap_ci(yy, r, "auprc")
            mm = all_metrics(yy, r)
            prow.append({"model": name, "subset": subset, "n": int(ok.sum()), "prevalence": float(yy.mean()),
                         "auprc": mm["auprc"], "auprc_lo": lo, "auprc_hi": hi, "auroc": mm["auroc"]})
    pub = pd.DataFrame(prow)
    pub.to_csv(f"{a.out}/v2_published.csv", index=False)

    # ---- strata: clinvar-only model by ClinVar status
    srows = []
    for keyc, g in pred[(pred["condition"] == "clinvar") & (pred["repeat"] == 0)].groupby(["setting", "model"]):
        for st, gs in g.groupby("status"):
            yy = gs["label"].to_numpy()
            r = {"setting": keyc[0], "model": keyc[1], "status": st, "n": len(yy), "prevalence": float(yy.mean()),
                 "mean_p_platt": float(gs["p_platt"].mean())}
            if len(np.unique(yy)) == 2:
                r["auprc_ours"] = average_precision_score(yy, gs["p_platt"])
                for name in PRED:
                    sc = pub_score(name, gs["variant_key"].to_numpy(), ann_i)
                    ok = np.isfinite(sc)
                    if ok.sum() and len(np.unique(yy[ok])) == 2:
                        r[f"auprc_{name}"] = average_precision_score(yy[ok], sc[ok])
            srows.append(r)
    strata = pd.DataFrame(srows)
    strata.to_csv(f"{a.out}/v2_strata.csv", index=False)

    # ---- paired comparison against AlphaMissense (Platt rows, all subset, repeat 0)
    vrows = []
    for keyc, g in pred[pred["repeat"] == 0].groupby(cfg):
        sc = pub_score("AlphaMissense", g["variant_key"].to_numpy(), ann_i)
        ok = np.isfinite(sc)
        yy = g["label"].to_numpy()[ok]
        lo, hi, pwin = paired_boot(yy, g["p_platt"].to_numpy()[ok], sc[ok])
        vrows.append({**dict(zip(cfg, keyc)),
                      "auprc_ours": average_precision_score(yy, g["p_platt"].to_numpy()[ok]),
                      "auprc_alphamissense": average_precision_score(yy, sc[ok]),
                      "diff_lo": lo, "diff_hi": hi, "frac_boot_ours_better": pwin})
    vs = pd.DataFrame(vrows)
    vs["diff"] = vs["auprc_ours"] - vs["auprc_alphamissense"]
    vs.to_csv(f"{a.out}/v2_vs_alphamissense.csv", index=False)

    pd.set_option("display.width", 250)
    show = summ[(summ["calibration"] == "platt") & (summ["subset"] == "all")]
    print("\n=== SGE, region-held-out. AUPRC (Platt), all variants ===")
    print(show[cfg + ["n_train", "auprc", "auprc_lo", "auprc_hi", "auroc", "brier", "ece"]].round(3).to_string(index=False))
    print("\n=== Published, same variants ===\n", pub.round(3).to_string(index=False))
    print("\n=== ClinVar-only model by ClinVar status of the variant ===\n", strata.round(3).to_string(index=False))
    print("\n=== Ours minus AlphaMissense (paired bootstrap 95% CI) ===")
    print(vs[cfg + ["auprc_ours", "auprc_alphamissense", "diff", "diff_lo", "diff_hi"]].round(3).to_string(index=False))
    print(f"\nWrote results to {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labeled", required=True)
    ap.add_argument("--vus", required=True)
    ap.add_argument("--annotations", default="data/annotations.csv")
    ap.add_argument("--findlay", required=True)
    ap.add_argument("--findlay-annotations", required=True)
    ap.add_argument("--out", default="results/v2")
    ap.add_argument("--models", default="lr,lgbm", type=lambda s: s.split(","))
    ap.add_argument("--settings", default="independent,independent_noaf,predictors", type=lambda s: s.split(","))
    ap.add_argument("--fracs", default="0.1,0.25,0.5,1.0", type=lambda s: [float(x) for x in s.split(",")])
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--no-tune", action="store_true")
    main(ap.parse_args())