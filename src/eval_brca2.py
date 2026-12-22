"""Second external test: a gene the model has never seen (BRCA2, Huang et al. DNA-binding-domain SGE).

Usage (after prepare_brca2.py and annotating the BRCA2 variants):
  python src/eval_brca2.py --labeled data/labeled.csv --annotations data/annotations.csv ^
      --findlay data/findlay_variants.csv --findlay-annotations data/annotations_findlay.csv ^
      --brca2 data/brca2_variants.csv --brca2-annotations data/annotations_brca2.csv --out results/brca2

Test set: BRCA2 missense variants with a functional label (1 = loss of function). Training schemes:
  A_clinvar_other_genes      ClinVar labels of BRCA1, PALB2, ATM, CHEK2 only (BRCA2 completely unseen)
  B_plus_brca1_sge           A + the BRCA1 saturation-editing labels (functional labels from another gene)
  C_clinvar_incl_brca2       all ClinVar labels minus variants present in the BRCA2 test table (in-gene ClinVar labels)
Settings: independent / independent_noaf / predictors (published scores as inputs). Models: lr, lgbm.
Outputs: b2_summary.csv, b2_published.csv, b2_strata.csv, b2_vs_alphamissense.csv, b2_recalibration.csv,
b2_predictions.csv.  The recalibration table refits ONLY a Platt map on n BRCA2 labels (10-residue blocks)."""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from evaluate import all_metrics, bootstrap_ci
from modeling import KINDS, build_features, fit_predict, load_annotations
from research_v2 import PRED, SETTINGS, paired_boot, pub_score
from splits import region_groups

COLS = ["variant_key", "gene", "pos", "ref_aa", "alt_aa", "label"]


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def main(a):
    os.makedirs(a.out, exist_ok=True)
    lab = pd.read_csv(a.labeled)[COLS]
    fl = pd.read_csv(a.findlay)[COLS]
    b2 = pd.read_csv(a.brca2)
    comb = pd.concat([lab.assign(source="clinvar"), fl.assign(source="sge1"), b2[COLS].assign(source="sge2")],
                     ignore_index=True)
    ann = load_annotations([a.annotations, a.findlay_annotations, a.brca2_annotations])
    ann_i = ann.set_index("variant_key")
    y = comb["label"].to_numpy().astype(int)
    genes = comb["gene"].to_numpy()
    groups = region_groups(comb)
    src = comb["source"].to_numpy()
    keys = comb["variant_key"].to_numpy()
    te = np.where(src == "sge2")[0]
    b2k = set(b2["variant_key"])
    status = np.where(b2["in_clinvar_labeled"].to_numpy() == 1, "ClinVar labeled",
                      np.where(b2["in_clinvar_vus"].to_numpy() == 1, "ClinVar VUS", "not in ClinVar"))
    status = pd.Series(status, index=b2["variant_key"]).reindex(keys[te]).to_numpy()
    print(f"BRCA2 test variants {len(te)} ({int(y[te].sum())} LOF, prevalence {y[te].mean():.3f}); "
          f"status: {pd.Series(status).value_counts().to_dict()}")
    cv = src == "clinvar"
    schemes = {
        "A_clinvar_other_genes": np.where(cv & (genes != "BRCA2"))[0],
        "B_plus_brca1_sge": np.where((cv & (genes != "BRCA2")) | (src == "sge1"))[0],
        "C_clinvar_incl_brca2": np.where(cv & ~np.isin(keys, list(b2k)))[0],
    }
    Xs = {s: build_features(comb, ann, SETTINGS[s][0], include_position=False, use_af=SETTINGS[s][1])
          for s in a.settings}
    recs = []
    for sch, tr in schemes.items():
        print(f"{sch}: {len(tr)} training variants ({int(y[tr].sum())} positive)", flush=True)
        for s in a.settings:
            for m in a.models:
                for rep in range(a.repeats):
                    P, _ = fit_predict(Xs[s], y, groups, tr, te, kind=m, inner_groups=genes, seed=rep,
                                       tune_models=not a.no_tune)
                    recs.append(pd.DataFrame({"repeat": rep, "scheme": sch, "setting": s, "model": m,
                                              "n_train": len(tr), "variant_key": keys[te], "label": y[te],
                                              "status": status, **{f"p_{k}": P[k] for k in KINDS}}))
    pred = pd.concat(recs, ignore_index=True)
    pred.to_csv(f"{a.out}/b2_predictions.csv", index=False)
    cfg = ["scheme", "setting", "model"]

    rows = []
    for keyc, g in pred.groupby(cfg):
        for subset in ("all", "not_in_clinvar_labeled"):
            gg = g if subset == "all" else g[g["status"] != "ClinVar labeled"]
            for cal in KINDS:
                per = [all_metrics(r["label"].to_numpy(), r[f"p_{cal}"].to_numpy()) for _, r in gg.groupby("repeat")]
                r0 = gg[gg["repeat"] == 0]
                lo, hi = (bootstrap_ci(r0["label"].to_numpy(), r0[f"p_{cal}"].to_numpy(), "auprc")
                          if cal == "platt" else (np.nan, np.nan))
                rows.append({**dict(zip(cfg, keyc)), "subset": subset, "calibration": cal, "n": len(r0),
                             "prevalence": float(r0["label"].mean()), "n_train": int(g["n_train"].mean()),
                             **{k: float(np.nanmean([d[k] for d in per])) for k in ("auprc", "auroc", "brier", "ece", "mcc")},
                             "auprc_lo": lo, "auprc_hi": hi})
    summ = pd.DataFrame(rows); summ.to_csv(f"{a.out}/b2_summary.csv", index=False)

    p0 = pred[(pred["repeat"] == 0) & (pred["scheme"] == "A_clinvar_other_genes") &
              (pred["setting"] == a.settings[0]) & (pred["model"] == a.models[0])]
    prow = []
    for subset in ("all", "not_in_clinvar_labeled"):
        g = p0 if subset == "all" else p0[p0["status"] != "ClinVar labeled"]
        for name in PRED:
            sc = pub_score(name, g["variant_key"].to_numpy(), ann_i)
            ok = np.isfinite(sc); yy = g["label"].to_numpy()[ok]
            r = pd.Series(sc[ok]).rank(pct=True).to_numpy()
            lo, hi = bootstrap_ci(yy, r, "auprc"); mm = all_metrics(yy, r)
            prow.append({"model": name, "subset": subset, "n": int(ok.sum()), "prevalence": float(yy.mean()),
                         "auprc": mm["auprc"], "auprc_lo": lo, "auprc_hi": hi, "auroc": mm["auroc"]})
    pub = pd.DataFrame(prow); pub.to_csv(f"{a.out}/b2_published.csv", index=False)

    srows = []
    for keyc, g in pred[pred["repeat"] == 0].groupby(cfg):
        for st, gs in g.groupby("status"):
            yy = gs["label"].to_numpy()
            r = {**dict(zip(cfg, keyc)), "status": st, "n": len(yy), "prevalence": float(yy.mean()),
                 "mean_p_platt": float(gs["p_platt"].mean())}
            if len(np.unique(yy)) == 2:
                r["auprc_ours"] = average_precision_score(yy, gs["p_platt"])
                for name in PRED:
                    sc = pub_score(name, gs["variant_key"].to_numpy(), ann_i); ok = np.isfinite(sc)
                    if ok.sum() and len(np.unique(yy[ok])) == 2:
                        r[f"auprc_{name}"] = average_precision_score(yy[ok], sc[ok])
            srows.append(r)
    strata = pd.DataFrame(srows); strata.to_csv(f"{a.out}/b2_strata.csv", index=False)

    vrows = []
    for keyc, g in pred[pred["repeat"] == 0].groupby(cfg):
        sc = pub_score("AlphaMissense", g["variant_key"].to_numpy(), ann_i); ok = np.isfinite(sc)
        yy = g["label"].to_numpy()[ok]
        lo, hi, pw = paired_boot(yy, g["p_platt"].to_numpy()[ok], sc[ok])
        vrows.append({**dict(zip(cfg, keyc)), "auprc_ours": average_precision_score(yy, g["p_platt"].to_numpy()[ok]),
                      "auprc_alphamissense": average_precision_score(yy, sc[ok]), "diff_lo": lo, "diff_hi": hi})
    vs = pd.DataFrame(vrows); vs["diff"] = vs["auprc_ours"] - vs["auprc_alphamissense"]
    vs.to_csv(f"{a.out}/b2_vs_alphamissense.csv", index=False)

    # recalibration with n local BRCA2 labels (Platt map only), blocks of 10 residues
    rng = np.random.default_rng(0)
    pos_b2 = b2.drop_duplicates("variant_key").set_index("variant_key")["pos"]
    rrows = []
    for keyc, g in pred[pred["repeat"] == 0].groupby(cfg):
        yy, z = g["label"].to_numpy(int), logit(g["p_platt"].to_numpy())
        block = pos_b2.reindex(g["variant_key"]).to_numpy(int) // 10
        ub = np.unique(block)
        base = all_metrics(yy, g["p_platt"].to_numpy())
        rrows.append({**dict(zip(cfg, keyc)), "n_cal": 0, "ece": base["ece"], "brier": base["brier"], "reps_used": 1})
        for n in a.sizes:
            e, b = [], []
            for _ in range(a.recal_reps):
                cal = np.zeros(len(yy), bool)
                for blk in rng.permutation(ub):
                    cal |= block == blk
                    if cal.sum() >= n:
                        break
                tt = ~cal
                if len(np.unique(yy[cal])) < 2 or len(np.unique(yy[tt])) < 2 or tt.sum() < 50:
                    continue
                lr = LogisticRegression(C=1e6, max_iter=1000).fit(z[cal].reshape(-1, 1), yy[cal])
                m = all_metrics(yy[tt], lr.predict_proba(z[tt].reshape(-1, 1))[:, 1])
                e.append(m["ece"]); b.append(m["brier"])
            if e:
                rrows.append({**dict(zip(cfg, keyc)), "n_cal": n, "ece": np.mean(e), "brier": np.mean(b), "reps_used": len(e)})
        rrows.append({**dict(zip(cfg, keyc)), "n_cal": -1, "ece": np.nan, "brier": yy.mean() * (1 - yy.mean()), "reps_used": 0})
    rec = pd.DataFrame(rrows); rec.to_csv(f"{a.out}/b2_recalibration.csv", index=False)

    pd.set_option("display.width", 250)
    show = summ[(summ["calibration"] == "platt") & (summ["subset"] == "all")]
    print("\n=== BRCA2 (unseen gene): AUPRC (Platt), all variants; mean of repeats, CI from repeat 0 ===")
    print(show[cfg + ["n_train", "prevalence", "auprc", "auprc_lo", "auprc_hi", "auroc", "brier", "ece"]].round(3).to_string(index=False))
    print("\n=== Published, same variants ===\n", pub.round(3).to_string(index=False))
    print("\n=== By ClinVar status of the BRCA2 variant (repeat 0) ===\n", strata.round(3).to_string(index=False))
    print("\n=== Ours minus AlphaMissense (paired bootstrap 95% CI, repeat 0) ===\n",
          vs[cfg + ["auprc_ours", "auprc_alphamissense", "diff", "diff_lo", "diff_hi"]].round(3).to_string(index=False))
    print("\n=== Recalibration with n local BRCA2 labels (n_cal 0 = as trained; -1 = Brier of the base rate) ===\n",
          rec.round(3).to_string(index=False))
    print(f"\nWrote results to {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labeled", required=True)
    ap.add_argument("--annotations", default="data/annotations.csv")
    ap.add_argument("--findlay", required=True)
    ap.add_argument("--findlay-annotations", required=True)
    ap.add_argument("--brca2", required=True)
    ap.add_argument("--brca2-annotations", required=True)
    ap.add_argument("--out", default="results/brca2")
    ap.add_argument("--models", default="lr,lgbm", type=lambda s: s.split(","))
    ap.add_argument("--settings", default="independent,independent_noaf,predictors", type=lambda s: s.split(","))
    ap.add_argument("--sizes", default="10,25,50,100,200,400", type=lambda s: [int(x) for x in s.split(",")])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--recal-reps", type=int, default=100)
    ap.add_argument("--no-tune", action="store_true")
    main(ap.parse_args())