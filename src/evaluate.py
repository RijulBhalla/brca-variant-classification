"""Step 6: evaluation metrics, calibration, bootstrap CIs, selective prediction."""

import numpy as np
from sklearn.metrics import (average_precision_score, roc_auc_score, matthews_corrcoef, brier_score_loss)


def ece(y, p, n_bins=10):
    """Expected calibration error with equal-width bins."""
    y, p = np.asarray(y), np.asarray(p)
    idx = np.clip(np.digitize(p, np.linspace(0, 1, n_bins+1)[1:-1]), 0, n_bins-1)
    total = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return total

def _need_both(y):
    return len(np.unique(y)) == 2

def all_metrics(y, p, threshold=0.5):
    y, p = np.asarray(y), np.asarray(p)
    ok = _need_both(y)
    return {
        "n": len(y), "n_pathogenic": int(y.sum()),
        "auprc": average_precision_score(y, p) if ok else np.nan,
        "auroc": roc_auc_score(y, p) if ok else np.nan,
        "mcc": matthews_corrcoef(y, (p >= threshold).astype(int)) if ok else np.nan,
        "brier": brier_score_loss(y, p),
        "ece": ece(y, p),
    }

def bootstrap_ci(y, p, metric="auprc", n_boot=1000, seed=0, alpha=0.05):
    y, p = np.asarray(y), np.asarray(p)
    fn = average_precision_score if metric == "auprc" else roc_auc_score
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if _need_both(y[i]):
            vals.append(fn(y[i], p[i]))
    if not vals:
        return (np.nan, np.nan)
    return tuple(np.quantile(vals, [alpha / 2, 1 - alpha / 2]))

def reliability_table(y, p, n_bins=10):
    """Per-bin mean predicted prob vs observed rate (for a reliability diagram)."""
    y, p = np.asarray(y), np.asarray(p)
    idx = np.clip(np.digitize(p, np.linspace(0, 1, n_bins+1)[1:-1]), 0, n_bins-1)
    rows = [(p[idx == b].mean(), y[idx == b].mean(), int((idx == b).sum()))
            for b in range(n_bins) if (idx == b).any()]
    return np.array(rows) # columns: mean_pred, frac_pos, count

def selective_curve(y, p, n_points=20):
    """Accuracy when only the most confident fraction of variants is classified."""
    y, p = np.asarray(y), np.asarray(p)
    conf = np.maximum(p, 1-p)
    order = np.argsort(-conf)
    correct = ((p >= 0.5).astype(int) == y)[order]
    out = []
    for c in np.linspace(0.1, 1.0, n_points):
        k = max(1, int(round(c * len(y))))
        out.append((c, correct[:k].mean()))
    return np.array(out) # columns: coverage, accuracy