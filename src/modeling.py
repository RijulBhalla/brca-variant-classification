"""Shared modeling code used by run_baseline.py, eval_brca1.py and score_vus.py.

  * load_annotations / build_features : feature settings from the proposal
        'substitution' : amino-acid-change features only
        'independent'  : + conservation + allele frequency (setting a; --no-af drops frequency)
        'predictors'   : + published predictor scores REVEL / AlphaMissense / ESM1b (setting b)
  * make_model        : logistic regression ('lr'), gradient boosting ('lgbm'), small MLP ('mlp')
  * tune              : nested CV for hyperparameters, run INSIDE the training data only
  * fit_predict       : tune -> fit -> calibrate on a group-held-out validation slice -> predict
"""

import re

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from calibrate import fit_calibrators
from features import substitution_features
from fetch_dbnsfp import CONSERVATION_COLS
from splits import holdout_groups

try:  # LightGBM if installed (pip install lightgbm); otherwise sklearn's histogram GBM
    from lightgbm import LGBMClassifier
    HAVE_LGBM = True
except Exception:
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAVE_LGBM = False

GENES = ["BRCA1", "BRCA2", "PALB2", "ATM", "CHEK2"]
AF_RAW = ["af_gnomad", "af_gnomad_popmax", "af_dbnsfp_popmax"]
AF_COLS = AF_RAW + ["af_observed"]
PRED_COLS = ["REVEL_score", "AlphaMissense_score", "ESM1b_score"]
KINDS = ("raw", "platt", "isotonic")


# ----------------------------------------------------------------------------- features
def load_annotations(paths):
    """Read one or more annotation CSVs (from prepare_annotations.py) into one table."""
    if isinstance(paths, str):
        paths = [paths]
    ann = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    ann["variant_key"] = ann["variant_key"].astype(str).str.replace(r"^chr", "", regex=True)
    return ann.drop_duplicates("variant_key").reset_index(drop=True)


def _merge(df, ann, cols):
    missing = [c for c in cols if c not in ann.columns]
    if missing:
        raise ValueError(f"annotation table lacks columns {missing}")
    A = df[["variant_key"]].merge(ann[["variant_key"] + list(cols)], on="variant_key", how="left")
    A = A[list(cols)].copy()
    A.index = df.index
    return A


def build_features(df, ann, setting="substitution", include_position=False, use_af=True,
                   gene_onehot=False):
    """Feature matrix with the same index as df.
    include_position : absolute protein position (only meaningful for within-gene region splits)
    gene_onehot      : gene identity (only meaningful for region splits; cannot transfer to an unseen gene)"""
    if setting not in ("substitution", "independent", "predictors"):
        raise ValueError(f"unknown setting {setting!r}")
    X = substitution_features(df, include_position=include_position)
    extra = []
    if setting in ("independent", "predictors"):
        extra += CONSERVATION_COLS + (AF_COLS if use_af else [])
    if setting == "predictors":
        extra += PRED_COLS
    if extra:
        A = _merge(df, ann, extra)
        for c in AF_RAW:                     # allele frequencies span orders of magnitude
            if c in A:
                A[c] = np.log10(A[c].astype(float) + 1e-6)
        X = pd.concat([X, A], axis=1)
    if gene_onehot:
        for g in GENES:
            X[f"gene_{g}"] = (df["gene"] == g).astype(int)
    X.columns = [re.sub(r"[^0-9A-Za-z_]", "_", c) for c in X.columns]   # LightGBM-safe names
    return X


# ----------------------------------------------------------------------------- models
GRIDS = {
    "lr": [{"C": c} for c in (0.01, 0.1, 1.0)],
    "lgbm": [{"num_leaves": nl, "n_estimators": ne} for nl in (4, 8, 16) for ne in (100, 300)],
    "mlp": [{"hidden": h, "alpha": a} for h in ((16,), (32, 16)) for a in (1e-3, 1e-1)],
}


def make_model(kind, **p):
    if kind == "lr":
        return Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                         ("sc", StandardScaler()),
                         ("lr", LogisticRegression(C=p.get("C", 1.0), class_weight="balanced",
                                                   max_iter=2000))])
    if kind == "lgbm":                       # trees handle NaN natively: no imputer
        nl, ne = p.get("num_leaves", 8), p.get("n_estimators", 200)
        if HAVE_LGBM:
            return LGBMClassifier(n_estimators=ne, learning_rate=0.05, num_leaves=nl,
                                  min_child_samples=20, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.8, reg_lambda=1.0, class_weight="balanced",
                                  random_state=0, n_jobs=1, verbose=-1)
        return HistGradientBoostingClassifier(max_iter=ne, learning_rate=0.05, max_leaf_nodes=nl,
                                              min_samples_leaf=20, l2_regularization=1.0,
                                              class_weight="balanced", random_state=0)
    if kind == "mlp":
        return Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                         ("sc", StandardScaler()),
                         ("mlp", MLPClassifier(hidden_layer_sizes=p.get("hidden", (32, 16)),
                                               alpha=p.get("alpha", 1e-2), early_stopping=True,
                                               validation_fraction=0.15, n_iter_no_change=15,
                                               max_iter=500, random_state=0))])
    raise ValueError(f"unknown model kind {kind!r}")


def decision_scores(model, X):
    """Real-valued score for calibration: decision_function if available, else logit of proba."""
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X), dtype=float)
    p = np.clip(model.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


# ----------------------------------------------------------------------------- tuning
def tune(kind, X, y, idx, inner_groups, seed=0, max_folds=4):
    """Nested CV: pick hyperparameters by mean AUPRC over grouped inner folds that use ONLY
    the rows in idx (the training slice). inner_groups is a full-length array
    (genes for leave-one-gene-out, region groups for region blocks)."""
    grid = GRIDS[kind]
    if len(grid) == 1:
        return grid[0]
    idx = np.asarray(idx)
    g = np.asarray(inner_groups)[idx]
    n_splits = min(max_folds, len(np.unique(g)))
    if n_splits < 2:
        return grid[0]
    yi = y[idx]
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(cv.split(np.zeros(len(idx)), yi, g))
    best, best_score = grid[0], -np.inf
    for params in grid:
        sc = []
        for a, b in folds:
            if len(np.unique(yi[a])) < 2 or len(np.unique(yi[b])) < 2:
                continue
            m = make_model(kind, **params).fit(X.iloc[idx[a]], yi[a])
            sc.append(average_precision_score(yi[b], m.predict_proba(X.iloc[idx[b]])[:, 1]))
        s = float(np.mean(sc)) if sc else -np.inf
        if s > best_score:
            best, best_score = params, s
    return best


# ----------------------------------------------------------------------------- predict
def fit_predict(X, y, groups, tr, te, kind="lr", inner_groups=None, seed=0, tune_models=True):
    """Train on a fit slice of tr (hyperparameters tuned inside that slice), calibrate on a
    group-held-out validation slice of tr, predict test rows te.
    Returns ({"raw": p, "platt": p, "isotonic": p}, chosen_params)."""
    inner = groups if inner_groups is None else inner_groups
    fit_idx, val_idx = holdout_groups(tr, groups, frac=0.2, seed=seed)
    params = tune(kind, X, y, fit_idx, inner, seed) if tune_models else GRIDS[kind][0]
    model = make_model(kind, **params).fit(X.iloc[fit_idx], y[fit_idx])

    out = {"raw": model.predict_proba(X.iloc[te])[:, 1]}
    if not np.isfinite(out["raw"]).all():
        bad = X.iloc[te].replace([np.inf, -np.inf], np.nan).isna().sum()
        raise ValueError(f"non-finite raw predictions; feature columns with NaN/inf in test rows: "
                         f"{bad[bad > 0].to_dict()}")

    s_te = decision_scores(model, X.iloc[te])
    cals = fit_calibrators(decision_scores(model, X.iloc[val_idx]), y[val_idx])
    for k in ("platt", "isotonic"):
        out[k] = cals[k].predict(s_te) if k in cals else out["raw"]
        if not np.isfinite(out[k]).all():
            raise ValueError(f"non-finite {k}-calibrated predictions "
                             f"(val size={len(val_idx)}, val positives={int(y[val_idx].sum())})")
    return out, params