"""Reverse cross-gene test: do functional labels from BRCA2 help on BRCA1 (a gene the model has not seen)?

Usage:
  python eval_reverse.py --labeled real/labeled.csv --annotations annotations.csv ^
      --findlay findlay/findlay_variants.csv --findlay-annotations findlay/annotations_findlay.csv ^
      --brca2 brca2_strong/brca2_variants.csv --brca2-annotations brca2/annotations_brca2.csv ^
      --out results/reverse

Test set: the 1,917 BRCA1 SGE variants (Findlay). Training schemes (BRCA1 ClinVar labels are always excluded
except in C):
  A_clinvar_other_genes   ClinVar BRCA2, PALB2, ATM, CHEK2 only
  B_plus_brca2_sge        A + BRCA2 saturation-editing labels (the reverse of eval_brca2.py scheme B)
  C_clinvar_incl_brca1    all ClinVar minus the variants in the test table (in-gene clinical labels)
  D_brca2_sge_only        BRCA2 editing labels alone (no ClinVar at all)
Settings / models as in eval_brca2.py. Outputs: rv_summary.csv, rv_published.csv, rv_vs_alphamissense.csv,
rv_predictions.csv. Compare B with A for the gain from functional labels in this direction."""

import argparse
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from evaluate import all_metrics, bootstrap_ci
from modeling import KINDS, build_features, fit_predict, load_annotations
from research_v2 import PRED, SETTINGS, paired_boot, pub_score
from splits import region_groups

COLS = ["variant_key", "gene", "pos", "ref_aa", "alt_aa", "label"]


def main(a):
    os.makedirs(a.out, exist_ok=True)
    lab = pd.read_csv(a.labeled)[COLS]
    fl = pd.read_csv(a.findlay)
    b2 = pd.read_csv(a.brca2)[COLS]
    comb = pd.concat([lab.assign(source="clinvar"), fl[COLS].assign(source="sge1"), b2.assign(source="sge2")],
                     ignore_index=True)
    ann = load_annotations([a.annotations, a.findlay_annotations, a.brca2_annotations])
    ann_i = ann.set_index("variant_key")
    y = comb["label"].to_numpy().astype(int)
    genes, src, keys = comb["gene"].to_numpy(), comb["source"].to_numpy(), comb["variant_key"].to_numpy()
    groups = region_groups(comb)
    te = np.where(src == "sge1")[0]
    labeled_keys = set(fl.loc[fl["in_clinvar_labeled"] == 1, "variant_key"])
    status = np.where(np.isin(keys[te], list(labeled_keys)), "ClinVar labeled", "other")
    print(f"BRCA1 test variants {len(te)} ({int(y[te].sum())} LOF, prevalence {y[te].mean():.3f})")
    cv = src == "clinvar"
    schemes = {
        "A_clinvar_other_genes": np.where(cv & (genes != "BRCA1"))[0],
        "B_plus_brca2_sge": np.where((cv & (genes != "BRCA1")) | (src == "sge2"))[0],
        "C_clinvar_incl_brca1": np.where(cv & ~np.isin(keys, keys[te]))[0],
        "D_brca2_sge_only": np.where(src == "sge2")[0],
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
    pred.to_csv(f"{a.out}/rv_predictions.csv", index=False)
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
    summ = pd.DataFrame(rows); summ.to_csv(f"{a.out}/rv_summary.csv", index=False)

    p0 = pred[(pred["repeat"] == 0) & (pred["scheme"] == "A_clinvar_other_genes") &
              (pred["setting"] == a.settings[0]) & (pred["model"] == a.models[0])]
    prow = []
    for subset in ("all", "not_in_clinvar_labeled"):
        g = p0 if subset == "all" else p0[p0["status"] != "ClinVar labeled"]
        for name in PRED:
            sc = pub_score(name, g["variant_key"].to_numpy(), ann_i); ok = np.isfinite(sc)
            yy = g["label"].to_numpy()[ok]
            r = pd.Series(sc[ok]).rank(pct=True).to_numpy()
            lo, hi = bootstrap_ci(yy, r, "auprc"); mm = all_metrics(yy, r)
            prow.append({"model": name, "subset": subset, "n": int(ok.sum()), "prevalence": float(yy.mean()),
                         "auprc": mm["auprc"], "auprc_lo": lo, "auprc_hi": hi, "auroc": mm["auroc"]})
    pub = pd.DataFrame(prow); pub.to_csv(f"{a.out}/rv_published.csv", index=False)

    vrows = []
    for keyc, g in pred[pred["repeat"] == 0].groupby(cfg):
        sc = pub_score("AlphaMissense", g["variant_key"].to_numpy(), ann_i); ok = np.isfinite(sc)
        yy = g["label"].to_numpy()[ok]
        lo, hi, _ = paired_boot(yy, g["p_platt"].to_numpy()[ok], sc[ok])
        vrows.append({**dict(zip(cfg, keyc)), "auprc_ours": average_precision_score(yy, g["p_platt"].to_numpy()[ok]),
                      "auprc_alphamissense": average_precision_score(yy, sc[ok]), "diff_lo": lo, "diff_hi": hi})
    vs = pd.DataFrame(vrows); vs["diff"] = vs["auprc_ours"] - vs["auprc_alphamissense"]
    vs.to_csv(f"{a.out}/rv_vs_alphamissense.csv", index=False)

    pd.set_option("display.width", 250)
    show = summ[(summ["calibration"] == "platt") & (summ["subset"] == "all")]
    print("\n=== BRCA1 (test) AUPRC (Platt), all variants; mean of repeats, CI from repeat 0 ===")
    print(show[cfg + ["n_train", "prevalence", "auprc", "auprc_lo", "auprc_hi", "auroc", "brier", "ece"]].round(3).to_string(index=False))
    print("\n=== Published, same variants ===\n", pub.round(3).to_string(index=False))
    print("\n=== Ours minus AlphaMissense (paired bootstrap 95% CI, repeat 0) ===\n",
          vs[cfg + ["auprc_ours", "auprc_alphamissense", "diff", "diff_lo", "diff_hi"]].round(3).to_string(index=False))
    print(f"\nWrote results to {a.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labeled", required=True)
    ap.add_argument("--annotations", default="annotations.csv")
    ap.add_argument("--findlay", required=True)
    ap.add_argument("--findlay-annotations", required=True)
    ap.add_argument("--brca2", required=True)
    ap.add_argument("--brca2-annotations", required=True)
    ap.add_argument("--out", default="results/reverse")
    ap.add_argument("--models", default="lr,lgbm", type=lambda s: s.split(","))
    ap.add_argument("--settings", default="independent,independent_noaf,predictors", type=lambda s: s.split(","))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--no-tune", action="store_true")
    main(ap.parse_args())