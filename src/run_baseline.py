"""Driver for steps 4-6 (REPLACES the old run_baseline.py).
Trains a classifier on grouped splits, calibrates it (calibrate.py), evaluates (evaluate.py).

Usage examples:
  python src/run_baseline.py --labeled data/labeled.csv --setting independent --model lr --out results/lr/independent
  python src/run_baseline.py --labeled data/labeled.csv --setting independent --no-af --model lgbm --out ...
  python src/run_baseline.py --labeled data/labeled.csv --setting independent --max-af 0.01 --out ...

--setting     substitution | independent | predictors   (see modeling.py)
--model       lr | lgbm | mlp
--no-af       drop allele-frequency features (ablation)
--max-af X    keep only variants with gnomAD popmax AF <= X (rare-variant restriction)
--gene-onehot add gene identity to the REGION-BLOCK split only (gene-aware vs gene-agnostic)
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

from evaluate import all_metrics, bootstrap_ci, reliability_table, selective_curve
from modeling import KINDS, build_features, fit_predict, load_annotations
from splits import logo_splits, region_block_splits, region_groups


def run_split(name, splits, X, y, genes, groups, inner, df, model):
    rows, preds = [], []
    for tag, tr, te in splits:
        P, params = fit_predict(X, y, groups, tr, te, kind=model, inner_groups=inner)
        for kind in KINDS:
            m = all_metrics(y[te], P[kind])
            lo, hi = bootstrap_ci(y[te], P[kind], "auprc")
            rows.append({"split": name, "heldout": tag, "calibration": kind,
                         "auprc_lo": lo, "auprc_hi": hi, "params": str(params), **m})
        preds.append(pd.DataFrame({"variant_key": df["variant_key"].iloc[te].values,
                                   "gene": genes[te], "label": y[te],
                                   **{f"p_{k}": P[k] for k in KINDS},
                                   "split": name, "heldout": tag}))
    return pd.DataFrame(rows), pd.concat(preds)


def run(labeled, out, annotations, setting="substitution", model="lr", use_af=True,
        max_af=None, gene_onehot=False, verbose=True):
    os.makedirs(out, exist_ok=True)
    df = pd.read_csv(labeled).reset_index(drop=True)
    ann = load_annotations(annotations)

    if max_af is not None:
        af = df[["variant_key"]].merge(ann[["variant_key", "af_gnomad_popmax"]],
                                       on="variant_key", how="left")["af_gnomad_popmax"]
        keep = (af <= max_af).to_numpy()
        print(f"--max-af {max_af}: keeping {int(keep.sum())} of {len(df)} labeled variants")
        df = df[keep].reset_index(drop=True)

    y, genes = df["label"].to_numpy().astype(int), df["gene"].to_numpy()
    bad = df[["gene", "pos", "ref_aa", "alt_aa", "label"]].isna().sum()
    if bad.any():
        print("WARNING: missing values in labeled.csv:", bad[bad > 0].to_dict())
    if verbose:
        print(pd.crosstab(df["gene"], df["label"].map({0: "benign", 1: "pathogenic"})))

    groups = region_groups(df)

    # Leave-one-gene-out: no gene identity / absolute position. Inner CV groups = genes.
    X_logo = build_features(df, ann, setting, include_position=False, use_af=use_af)
    if "blosum62" not in X_logo.columns:
        print("WARNING: no blosum62 feature (pip install biopython to enable it)")
    res1, pred1 = run_split("leave-one-gene-out", logo_splits(df), X_logo, y, genes, groups,
                            genes, df, model)

    # Region blocks: position (and optionally gene identity) are meaningful within a gene.
    X_reg = build_features(df, ann, setting, include_position=True, use_af=use_af,
                           gene_onehot=gene_onehot)
    res2, pred2 = run_split("region-block", region_block_splits(df), X_reg, y, genes, groups,
                            groups, df, model)

    res = pd.concat([res1, res2])
    res["model"], res["setting"] = model, setting
    res.to_csv(f"{out}/baseline_metrics.csv", index=False)
    preds = pd.concat([pred1, pred2])
    preds.to_csv(f"{out}/baseline_predictions.csv", index=False)
    with open(f"{out}/run_config.json", "w") as fh:
        json.dump(dict(labeled=labeled, annotations=annotations, setting=setting, model=model,
                       use_af=use_af, max_af=max_af, gene_onehot=gene_onehot, n=len(df),
                       n_features_logo=X_logo.shape[1], n_features_region=X_reg.shape[1]), fh, indent=2)

    if verbose:
        pd.set_option("display.width", 200)
        print(res[res.calibration == "platt"][["split", "heldout", "n", "n_pathogenic", "auprc",
                                               "auprc_lo", "auprc_hi", "auroc", "brier", "ece"]].round(3))

    # Pooled reliability + selective-prediction tables for plotting
    for kind in [f"p_{k}" for k in KINDS]:
        np.savetxt(f"{out}/reliability_logo_{kind}.csv",
                   reliability_table(pred1["label"], pred1[kind]), delimiter=",",
                   header="mean_pred,frac_pos,count", comments="")
    np.savetxt(f"{out}/selective_logo.csv", selective_curve(pred1["label"], pred1["p_platt"]),
               delimiter=",", header="coverage,accuracy", comments="")
    return res, preds


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labeled", required=True)
    ap.add_argument("--annotations", default="data/annotations.csv")
    ap.add_argument("--setting", choices=["substitution", "independent", "predictors"],
                    default="substitution")
    ap.add_argument("--model", choices=["lr", "lgbm", "mlp"], default="lr")
    ap.add_argument("--no-af", action="store_true")
    ap.add_argument("--max-af", type=float, default=None)
    ap.add_argument("--gene-onehot", action="store_true")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    run(a.labeled, a.out, a.annotations, a.setting, a.model, not a.no_af, a.max_af, a.gene_onehot)