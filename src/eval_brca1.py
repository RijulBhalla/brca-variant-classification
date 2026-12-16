"""External validation on BRCA1 saturation-genome-editing data (Findlay et al. 2018).

Usage:
  python src/eval_brca1.py --labeled data/labeled.csv --annotations data/annotations.csv ^
      --findlay data/findlay_variants.csv --findlay-annotations data/annotations_findlay.csv ^
      --setting independent --model lgbm --out results/brca1_external

Label: 1 = loss-of-function (non-functional), 0 = functional. The model never sees SGE measurements.
Two training schemes, because SGE data feeds into ClinVar classifications (evidence code PS3), so
ClinVar BRCA1 labels can carry SGE information:
  train_other_genes        : ClinVar labels of BRCA2/PALB2/ATM/CHEK2 only (cleanest, BRCA1 fully unseen)
  train_all_minus_overlap  : all five genes, minus every variant present in the Findlay table
Each is evaluated on all Findlay missense variants and on the subset with NO high-review ClinVar label.
REVEL / AlphaMissense / ESM1b are scored on the same subsets (rank-based AUPRC / AUROC)."""

import argparse
import os

import numpy as np
import pandas as pd

from evaluate import all_metrics, bootstrap_ci
from modeling import KINDS, build_features, fit_predict, load_annotations
from splits import region_groups

PRED = {"REVEL": "REVEL_score", "AlphaMissense": "AlphaMissense_score", "ESM1b": "ESM1b_score"}
COLS = ["variant_key", "gene", "pos", "ref_aa", "alt_aa", "label"]


def _row(scheme, subset, name, calib, y, p, params=""):
    m = all_metrics(y, p)
    lo, hi = bootstrap_ci(y, p, "auprc")
    return {"scheme": scheme, "subset": subset, "model": name, "calibration": calib,
            "prevalence": float(np.mean(y)), "auprc_lo": lo, "auprc_hi": hi, "params": params, **m}


def main(labeled, findlay, findlay_ann, annotations, setting, model, use_af, out):
    os.makedirs(out, exist_ok=True)
    lab = pd.read_csv(labeled)[COLS]
    fl = pd.read_csv(findlay)[COLS + ["in_clinvar_labeled"]]
    comb = pd.concat([lab.assign(source="clinvar"), fl[COLS].assign(source="findlay")], ignore_index=True)
    ann = load_annotations([annotations, findlay_ann])

    X = build_features(comb, ann, setting, include_position=False, use_af=use_af)
    y = comb["label"].to_numpy().astype(int)
    genes = comb["gene"].to_numpy()
    groups = region_groups(comb)
    is_cv = (comb["source"] == "clinvar").to_numpy()
    fl_keys, cv_keys = set(fl["variant_key"]), set(lab["variant_key"])

    te = np.where(~is_cv)[0]
    in_cv = comb["variant_key"].iloc[te].isin(cv_keys).to_numpy()      # Findlay variants with a ClinVar label
    subsets = {"all": np.ones(len(te), bool), "not_in_clinvar_labels": ~in_cv}
    schemes = {
        "train_other_genes": np.where(is_cv & (genes != "BRCA1"))[0],
        "train_all_minus_overlap": np.where(is_cv & ~comb["variant_key"].isin(fl_keys).to_numpy())[0],
    }
    print(f"Findlay test variants: {len(te)} ({int(y[te].sum())} LOF); "
          f"{int(in_cv.sum())} also have a ClinVar label")

    rows, preds = [], []
    for scheme, tr in schemes.items():
        print(f"{scheme}: training on {len(tr)} ClinVar variants "
              f"({int(y[tr].sum())} pathogenic)", flush=True)
        P, params = fit_predict(X, y, groups, tr, te, kind=model, inner_groups=genes)
        for sub, mask in subsets.items():
            if len(np.unique(y[te][mask])) < 2:
                continue
            for k in KINDS:
                rows.append(_row(scheme, sub, model, k, y[te][mask], P[k][mask], params))
        preds.append(pd.DataFrame({"variant_key": comb["variant_key"].iloc[te].values, "label": y[te],
                                   "in_clinvar_labeled": in_cv.astype(int), "scheme": scheme,
                                   **{f"p_{k}": P[k] for k in KINDS}}))

    # published predictors on the same subsets
    a = ann.set_index("variant_key")
    for sub, mask in subsets.items():
        keys = comb["variant_key"].iloc[te].to_numpy()[mask]
        yy = y[te][mask]
        for name, col in PRED.items():
            if col not in a.columns:
                continue
            s = pd.Series(keys).map(a[col]).to_numpy(float)
            ok = np.isfinite(s)
            if ok.sum() == 0 or len(np.unique(yy[ok])) < 2:
                continue
            s = -s[ok] if name == "ESM1b" else s[ok]
            r = _row("published", sub, name, "none", yy[ok], pd.Series(s).rank(pct=True).to_numpy())
            r["coverage"] = float(ok.mean())
            r["brier"] = r["ece"] = r["mcc"] = np.nan    # scores are not probabilities
            rows.append(r)

    res = pd.DataFrame(rows)
    res["auprc_minus_prevalence"] = res["auprc"] - res["prevalence"]
    res.to_csv(f"{out}/brca1_external_metrics.csv", index=False)
    pd.concat(preds).to_csv(f"{out}/brca1_external_predictions.csv", index=False)
    pd.set_option("display.width", 220)
    show = res[res["calibration"].isin(["platt", "none"])]
    print("\n=== BRCA1 external test (Platt-calibrated model vs published predictors) ===")
    print(show[["scheme", "subset", "model", "n", "n_pathogenic", "prevalence", "auprc", "auprc_lo",
                "auprc_hi", "auprc_minus_prevalence", "auroc", "brier", "ece"]].round(3).to_string(index=False))
    print(f"\nWrote results to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labeled", required=True)
    ap.add_argument("--annotations", default="data/annotations.csv")
    ap.add_argument("--findlay", required=True)
    ap.add_argument("--findlay-annotations", required=True)
    ap.add_argument("--setting", choices=["substitution", "independent", "predictors"], default="independent")
    ap.add_argument("--model", choices=["lr", "lgbm", "mlp"], default="lgbm")
    ap.add_argument("--no-af", action="store_true")
    ap.add_argument("--out", default="results/brca1_external")
    a = ap.parse_args()
    main(a.labeled, a.findlay, a.findlay_annotations, a.annotations, a.setting, a.model,
         not a.no_af, a.out)