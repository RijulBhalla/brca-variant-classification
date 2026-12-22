"""How does the NUMBER and COMPOSITION of features change accuracy in this problem?

Usage (same inputs as eval_brca2.py):
  python src/feature_analysis.py --labeled data/labeled.csv --annotations data/annotations.csv ^
      --findlay data/findlay_variants.csv --findlay-annotations data/annotations_findlay.csv ^
      --brca2 data/brca2_variants.csv --brca2-annotations data/annotations_brca2.csv ^
      --out results/features

Three evaluation targets, always trained on ClinVar labels of OTHER genes (the target gene is unseen):
  clinvar_logo   leave-one-gene-out on ClinVar (mean per-gene AUPRC over the five genes)
  brca1_sge      train on ClinVar BRCA2/PALB2/ATM/CHEK2, test on Findlay BRCA1 SGE labels
  brca2_sge      train on ClinVar BRCA1/PALB2/ATM/CHEK2, test on Huang BRCA2 SGE labels
Feature groups: substitution (amino-acid change), conservation, allele_freq, predictors (REVEL/AlphaMissense/ESM1b).

Experiments (--only f1,f2,f3,f4,f5 to run a subset):
  f1  every combination of the four groups (15 sets)           -> fa_groups.csv
  f2  random subsets of k features from the non-predictor pool   -> fa_random.csv
  f3  greedy forward selection, chosen on ClinVar-LOGO ONLY,
      external scores reported along the path                    -> fa_greedy.csv
  f4  training-set fraction x feature set (is it data or features?) -> fa_datasize.csv
  f5  PCA with k components on the non-predictor pool            -> fa_pca.csv
  f6  extra published scores (needs --extra data/annotations_extra.csv from add_extra_scores.py): which score groups
      add information to REVEL/AlphaMissense/ESM1b                  -> fa_extra_groups.csv
  f7  each extra score alone and added to the three published scores (marginal value) -> fa_extra_single.csv
Models: logistic regression for f2-f5 (fast, raw probabilities, AUPRC); f1 also reports Platt-calibrated metrics
and can run lgbm (--models lr lgbm). No hyperparameter tuning here, so differences reflect features, not tuning."""

import argparse
import itertools
import os
import re

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from evaluate import all_metrics, bootstrap_ci
from fetch_dbnsfp import CONSERVATION_COLS
from modeling import AF_COLS, PRED_COLS, build_features, fit_predict, load_annotations, make_model
from splits import region_groups

COLS = ["variant_key", "gene", "pos", "ref_aa", "alt_aa", "label"]
san = lambda c: re.sub(r"[^0-9A-Za-z_]", "_", c)
GROUPS_ORDER = ["substitution", "conservation", "allele_freq", "predictors"]
# dbNSFP 5.4a columns for f6/f7. "unsup" = built from sequence/evolution/population data without clinical labels;
# "sup" = trained on clinical (ClinVar-like) labels, so subject to the circularity discussed in the paper.
EXTRA_UNSUP = ["GPN_MSA_score", "popEVE_score", "MutFormer_score", "PrimateAI_score", "LIST-S2_score",
               "SIFT4G_score", "PROVEAN_score", "MutationAssessor_score"]
EXTRA_SUP = ["MetaRNN_score", "ClinPred_score", "BayesDel_noAF_score", "CADD_phred", "MutPred2_score",
             "DEOGEN2_score", "gMVP_score", "Polyphen2_HVAR_score", "M-CAP_score", "VEST4_score"]


def split_groups(columns):
    cons = {san(c) for c in CONSERVATION_COLS}
    af = {san(c) for c in AF_COLS}
    pr = {san(c) for c in PRED_COLS}
    out = {g: [] for g in GROUPS_ORDER}
    for c in columns:
        g = "conservation" if c in cons else "allele_freq" if c in af else "predictors" if c in pr else "substitution"
        out[g].append(c)
    return out


class Target:
    """A list of (train_idx, test_idx) folds plus how to score them."""

    def __init__(self, name, folds):
        self.name, self.folds = name, folds

    def usable(self, y):
        return [(tr, te) for tr, te in self.folds if len(np.unique(y[te])) == 2 and len(np.unique(y[tr])) == 2]


def lr_fit_predict(X, y, tr, te, cols, C=0.1, pca_k=None):
    if pca_k:
        m = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()),
                      ("pca", PCA(n_components=min(pca_k, len(cols)), random_state=0)),
                      ("lr", LogisticRegression(C=C, class_weight="balanced", max_iter=2000))])
    else:
        m = make_model("lr", C=C)
    m.fit(X.iloc[tr][cols], y[tr])
    return m.predict_proba(X.iloc[te][cols])[:, 1]


def score_auprc(X, y, target, cols, frac=1.0, seed=0, pca_k=None):
    """Mean AUPRC over the target's folds (one fold for external targets). frac subsamples the training rows."""
    rng = np.random.default_rng(seed)
    vals = []
    for tr, te in target.usable(y):
        if frac < 1.0:
            tr = rng.choice(tr, max(30, int(frac * len(tr))), replace=False)
            if len(np.unique(y[tr])) < 2:
                continue
        p = lr_fit_predict(X, y, tr, te, cols, pca_k=pca_k)
        vals.append(average_precision_score(y[te], p))
    return float(np.mean(vals)) if vals else np.nan


def main(a):
    os.makedirs(a.out, exist_ok=True)
    only = set(a.only.split(","))
    lab = pd.read_csv(a.labeled)[COLS]
    parts, anns = [lab.assign(source="clinvar")], [a.annotations]
    if a.findlay:
        parts.append(pd.read_csv(a.findlay)[COLS].assign(source="sge1"))
        anns.append(a.findlay_annotations)
    if a.brca2:
        parts.append(pd.read_csv(a.brca2)[COLS].assign(source="sge2"))
        anns.append(a.brca2_annotations)
    comb = pd.concat(parts, ignore_index=True)
    ann = load_annotations(anns)
    y = comb["label"].to_numpy().astype(int)
    genes, src = comb["gene"].to_numpy(), comb["source"].to_numpy()
    groups = region_groups(comb)
    cv = src == "clinvar"
    keys_all = comb["variant_key"].to_numpy()

    X = build_features(comb, ann, "predictors", include_position=False, use_af=True)
    G = split_groups(X.columns)
    print({g: len(v) for g, v in G.items()}, flush=True)
    pool = G["substitution"] + G["conservation"] + G["allele_freq"]      # non-predictor pool

    targets = [Target("clinvar_logo", [(np.where(cv & (genes != g))[0], np.where(cv & (genes == g))[0])
                                       for g in sorted(set(genes[cv]))])]
    if (src == "sge1").any():
        targets.append(Target("brca1_sge", [(np.where(cv & (genes != "BRCA1"))[0], np.where(src == "sge1")[0])]))
    if (src == "sge2").any():
        targets.append(Target("brca2_sge", [(np.where(cv & (genes != "BRCA2"))[0], np.where(src == "sge2")[0])]))
    for t in targets:
        te_n = sum(len(te) for _, te in t.folds)
        print(f"target {t.name}: {len(t.folds)} fold(s), {te_n} test variants", flush=True)

    # ---------------------------------------------------------------- F1: group combinations
    if "f1" in only:
        rows = []
        for r in range(1, 5):
            for combo in itertools.combinations(GROUPS_ORDER, r):
                cols = [c for g in combo for c in G[g]]
                for t in targets:
                    for m in a.models:
                        recs = []
                        for tr, te in t.usable(y):
                            P, _ = fit_predict(X[cols], y, groups, tr, te, kind=m, inner_groups=genes,
                                               seed=0, tune_models=False)
                            recs.append((te, P))
                        met = [all_metrics(y[te], P["platt"]) for te, P in recs]
                        row = {"target": t.name, "model": m, "groups": "+".join(combo), "n_groups": r,
                               "n_features": len(cols)}
                        for k in ("auprc", "auroc", "brier", "ece"):
                            row[k] = float(np.nanmean([d[k] for d in met]))
                        row["auprc_raw"] = float(np.nanmean([
                            average_precision_score(y[te], P["raw"]) for te, P in recs]))
                        if len(recs) == 1:
                            te, P = recs[0]
                            row["auprc_lo"], row["auprc_hi"] = bootstrap_ci(y[te], P["platt"], "auprc", n_boot=a.boot)
                            row["prevalence"] = float(y[te].mean())
                        rows.append(row)
                print("f1", "+".join(combo), flush=True)
        pd.DataFrame(rows).to_csv(f"{a.out}/fa_groups.csv", index=False)

    # ---------------------------------------------------------------- F2: random k-subsets
    if "f2" in only:
        rng = np.random.default_rng(0)
        ks = [k for k in (1, 2, 3, 4, 6, 8, 12, 16, 24) if k < len(pool)] + [len(pool)]
        rows = []
        for k in ks:
            for d in range(1 if k == len(pool) else a.draws):
                cols = list(rng.choice(pool, k, replace=False))
                comp = {g: len(set(cols) & set(G[g])) for g in GROUPS_ORDER[:3]}
                for t in targets:
                    rows.append({"target": t.name, "k": k, "draw": d, "auprc": score_auprc(X, y, t, cols),
                                 **{f"n_{g}": v for g, v in comp.items()}})
            print("f2 k =", k, flush=True)
        pd.DataFrame(rows).to_csv(f"{a.out}/fa_random.csv", index=False)

    # ---------------------------------------------------------------- F3: greedy forward selection
    if "f3" in only:
        gpool = pool + (G["predictors"] if a.greedy_predictors else [])
        sel_t = targets[0]
        chosen, rows, best_prev = [], [], -np.inf
        for step in range(1, min(a.max_feats, len(gpool)) + 1):
            cand = [(score_auprc(X, y, sel_t, chosen + [c]), c) for c in gpool if c not in chosen]
            s, c = max(cand)
            chosen.append(c)
            row = {"step": step, "added": c, "group": next(g for g in GROUPS_ORDER if c in G[g]),
                   "clinvar_logo": s}
            for t in targets[1:]:
                row[t.name] = score_auprc(X, y, t, chosen)
            rows.append(row)
            print(f"f3 step {step}: +{c}  logo={s:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(f"{a.out}/fa_greedy.csv", index=False)

    # ---------------------------------------------------------------- F4: data size x feature set
    if "f4" in only:
        sets = {"substitution": G["substitution"],
                "+conservation": G["substitution"] + G["conservation"],
                "+allele_freq (independent)": pool,
                "+predictors": pool + G["predictors"]}
        rows = []
        for name, cols in sets.items():
            for frac in a.fracs:
                for t in targets:
                    for rep in range(a.reps):
                        rows.append({"feature_set": name, "n_features": len(cols), "frac": frac, "target": t.name,
                                     "rep": rep, "auprc": score_auprc(X, y, t, cols, frac=frac, seed=rep)})
            print("f4", name, flush=True)
        pd.DataFrame(rows).to_csv(f"{a.out}/fa_datasize.csv", index=False)

    # ---------------------------------------------------------------- F5: PCA components
    if "f5" in only:
        rows = []
        for k in [k for k in (1, 2, 3, 4, 6, 8, 12, 16) if k < len(pool)] + [len(pool)]:
            for t in targets:
                rows.append({"target": t.name, "k_components": k, "auprc": score_auprc(X, y, t, pool, pca_k=k)})
        pd.DataFrame(rows).to_csv(f"{a.out}/fa_pca.csv", index=False)
        print("f5 done", flush=True)

    # ---------------------------------------------------------------- F6/F7: extra published scores
    if a.extra and ({"f6", "f7"} & only):
        ex = pd.read_csv(a.extra).drop_duplicates("variant_key").set_index("variant_key")
        un = [c for c in EXTRA_UNSUP if c in ex.columns]
        su = [c for c in EXTRA_SUP if c in ex.columns]
        Xe = pd.DataFrame({san(c): pd.Series(keys_all).map(ex[c]).to_numpy(float) for c in un + su}, index=X.index)
        Xa = pd.concat([X, Xe], axis=1)
        un, su = [san(c) for c in un], [san(c) for c in su]
        cov = {t.name: {c: float(Xe[c].iloc[np.concatenate([te for _, te in t.usable(y)])].notna().mean())
                        for c in un + su} for t in targets}
        pd.DataFrame(cov).rename_axis("score").reset_index().to_csv(f"{a.out}/fa_extra_coverage.csv", index=False)
        drop = [c for c in un + su if min(cov[t][c] for t in cov) < a.min_coverage]
        if drop:
            print(f"Dropping extra scores with coverage < {a.min_coverage} on some target: {drop}")
        un, su = [c for c in un if c not in drop], [c for c in su if c not in drop]
        pub3 = G["predictors"]
        sets = {"published3": pub3, "unsup_extra": un, "sup_extra": su,
                "published3+unsup_extra": pub3 + un, "published3+sup_extra": pub3 + su,
                "published3+unsup+sup": pub3 + un + su,
                "conservation+unsup_extra": G["conservation"] + un,
                "independent(26)+unsup_extra": pool + un}
        if "f6" in only:
            rows = []
            for name, cols in sets.items():
                if not cols:
                    continue
                for t in targets:
                    for m in a.models:
                        recs = []
                        for tr, te in t.usable(y):
                            P, _ = fit_predict(Xa[cols], y, groups, tr, te, kind=m, inner_groups=genes, seed=0,
                                               tune_models=False)
                            recs.append((te, P))
                        met = [all_metrics(y[te], P["platt"]) for te, P in recs]
                        row = {"target": t.name, "model": m, "set": name, "n_features": len(cols)}
                        for k in ("auprc", "auroc", "brier", "ece"):
                            row[k] = float(np.nanmean([d[k] for d in met]))
                        if len(recs) == 1:
                            te, P = recs[0]
                            row["auprc_lo"], row["auprc_hi"] = bootstrap_ci(y[te], P["platt"], "auprc", n_boot=a.boot)
                            row["prevalence"] = float(y[te].mean())
                        rows.append(row)
                print("f6", name, flush=True)
            pd.DataFrame(rows).to_csv(f"{a.out}/fa_extra_groups.csv", index=False)
        if "f7" in only:
            rows = []
            for c in un + su:   # (dropped low-coverage scores are skipped)
                kind = "unsup" if c in un else "sup"
                for t in targets:
                    base = score_auprc(Xa, y, t, pub3)
                    rows.append({"score": c, "kind": kind, "target": t.name, "alone": score_auprc(Xa, y, t, [c]),
                                 "published3": base, "published3_plus": score_auprc(Xa, y, t, pub3 + [c]),
                                 "coverage": cov[t.name][c]})
                print("f7", c, flush=True)
            d7 = pd.DataFrame(rows)
            d7["gain"] = d7["published3_plus"] - d7["published3"]
            d7.to_csv(f"{a.out}/fa_extra_single.csv", index=False)
            print("\n=== f7: each extra score alone, and gain when added to REVEL+AlphaMissense+ESM1b ===")
            print(d7.pivot_table(index=["score", "kind"], columns="target", values=["alone", "gain"]).round(3).to_string())

    # ---------------------------------------------------------------- console summary
    if "f1" in only:
        d = pd.read_csv(f"{a.out}/fa_groups.csv")
        d = d[d.model == a.models[0]]
        print("\n=== f1: AUPRC by feature-group combination (Platt) ===")
        print(d.pivot_table(index=["groups", "n_features"], columns="target", values="auprc").round(3).to_string())
    print(f"\nWrote results to {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", required=True)
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--findlay")
    ap.add_argument("--findlay-annotations")
    ap.add_argument("--brca2")
    ap.add_argument("--brca2-annotations")
    ap.add_argument("--out", default="results/features")
    ap.add_argument("--only", default="f1,f2,f3,f4,f5", help="add f6,f7 (needs --extra) or run only those")
    ap.add_argument("--min-coverage", type=float, default=0.0,
                    help="f6/f7: drop extra scores missing for more than this fraction on any target (use 0.9)")
    ap.add_argument("--extra", help="data/annotations_extra.csv from add_extra_scores.py (enables f6/f7)")
    ap.add_argument("--models", nargs="+", default=["lr"])
    ap.add_argument("--draws", type=int, default=30, help="random subsets per k in f2")
    ap.add_argument("--reps", type=int, default=5, help="subsampling repeats per cell in f4")
    ap.add_argument("--fracs", type=float, nargs="+", default=[0.02, 0.05, 0.1, 0.25, 0.5, 1.0])
    ap.add_argument("--max-feats", type=int, default=15)
    ap.add_argument("--greedy-predictors", action="store_true", help="let f3 pick REVEL/AlphaMissense/ESM1b too")
    ap.add_argument("--boot", type=int, default=500)
    main(ap.parse_args())