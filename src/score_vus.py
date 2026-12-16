"""Score the ClinVar VUS set (vus.csv) with a model trained on the labeled variants.

Usage:
  python src/score_vus.py --labeled data/labeled.csv --vus data/vus.csv --annotations data/annotations.csv ^
      --setting independent --model lgbm --scheme all --out results/vus

--scheme all   : train on all five genes, score every VUS (what you would deploy)
--scheme logo  : for each gene, train on the OTHER four genes and score that gene's VUS
                 (honest out-of-gene predictions)
Calls use the Platt-calibrated probability with an abstention band:
  p >= --high -> 'pathogenic',  p <= --low -> 'benign',  otherwise 'uncertain' (left unclassified)
This is exploratory / qualitative: VUS have no ground truth."""

import argparse
import os

import numpy as np
import pandas as pd

from modeling import KINDS, build_features, fit_predict, load_annotations
from splits import region_groups

PRED = {"REVEL": "REVEL_score", "AlphaMissense": "AlphaMissense_score", "neg_ESM1b": "ESM1b_score"}
COLS = ["variant_key", "gene", "pos", "ref_aa", "alt_aa"]


def main(labeled, vus, annotations, setting, model, scheme, use_af, low, high, out):
    os.makedirs(out, exist_ok=True)
    lab = pd.read_csv(labeled)
    v = pd.read_csv(vus)
    v = v[~v["variant_key"].isin(set(lab["variant_key"]))].drop_duplicates("variant_key").reset_index(drop=True)
    comb = pd.concat([lab[COLS + ["label"]].assign(source="clinvar"),
                      v[COLS].assign(label=-1, source="vus")], ignore_index=True)
    ann = load_annotations(annotations)
    X = build_features(comb, ann, setting, include_position=False, use_af=use_af)
    y = comb["label"].to_numpy().astype(int)
    genes = comb["gene"].to_numpy()
    groups = region_groups(comb)
    is_cv = (comb["source"] == "clinvar").to_numpy()
    vus_idx = np.where(~is_cv)[0]
    print(f"{int(is_cv.sum())} labeled variants for training, {len(vus_idx)} VUS to score")

    if scheme == "all":
        jobs = [("all", np.where(is_cv)[0], vus_idx)]
    else:
        jobs = [(g, np.where(is_cv & (genes != g))[0], vus_idx[genes[vus_idx] == g])
                for g in sorted(set(genes[vus_idx]))]
    parts = []
    for tag, tr, te in jobs:
        if len(te) == 0:
            continue
        print(f"training for {tag}: {len(tr)} variants -> scoring {len(te)} VUS", flush=True)
        P, params = fit_predict(X, y, groups, tr, te, kind=model, inner_groups=genes)
        d = comb.iloc[te][COLS].copy()
        for k in KINDS:
            d[f"p_{k}"] = P[k]
        parts.append(d)
    res = pd.concat(parts, ignore_index=True)
    res["call"] = np.where(res["p_platt"] >= high, "pathogenic",
                           np.where(res["p_platt"] <= low, "benign", "uncertain"))

    extra = [c for c in ("ClinicalSignificance", "ReviewStatus", "AlleleID") if c in v.columns]
    res = res.merge(v[["variant_key"] + extra], on="variant_key", how="left")
    a = ann.set_index("variant_key")
    for name, col in PRED.items():
        if col in a.columns:
            s = res["variant_key"].map(a[col]).astype(float)
            res[name] = -s if name.startswith("neg_") else s
    res.to_csv(f"{out}/vus_scored.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n=== VUS calls per gene (Platt-calibrated probability, abstention band "
          f"[{low}, {high}]) ===")
    ct = pd.crosstab(res["gene"], res["call"])
    print(ct)
    print((ct.div(ct.sum(axis=1), axis=0) * 100).round(1))
    print(f"\nOverall: {100 * (res['call'] != 'uncertain').mean():.1f}% of VUS classified, "
          f"{100 * (res['call'] == 'pathogenic').mean():.1f}% pathogenic, "
          f"{100 * (res['call'] == 'benign').mean():.1f}% benign")

    pc = [c for c in PRED if c in res.columns]
    if pc:
        print("\nSpearman correlation of model probability with published scores (higher = more damaging):")
        print(res[["p_platt"] + pc].corr(method="spearman")["p_platt"].drop("p_platt").round(3).to_string())
    if "ClinicalSignificance" in res.columns and res["ClinicalSignificance"].nunique() > 1:
        print("\nMean model probability by ClinVar VUS tier (VUS-high should score above VUS-low if the model is sensible):")
        print(res.groupby("ClinicalSignificance")["p_platt"].agg(["count", "mean"]).round(3))
    print(f"\nWrote {out}/vus_scored.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labeled", required=True)
    ap.add_argument("--vus", required=True)
    ap.add_argument("--annotations", default="data/annotations.csv")
    ap.add_argument("--setting", choices=["substitution", "independent", "predictors"], default="independent")
    ap.add_argument("--model", choices=["lr", "lgbm", "mlp"], default="lgbm")
    ap.add_argument("--scheme", choices=["all", "logo"], default="all")
    ap.add_argument("--no-af", action="store_true")
    ap.add_argument("--low", type=float, default=0.2)
    ap.add_argument("--high", type=float, default=0.8)
    ap.add_argument("--out", default="results/vus")
    a = ap.parse_args()
    main(a.labeled, a.vus, a.annotations, a.setting, a.model, a.scheme, not a.no_af, a.low, a.high, a.out)