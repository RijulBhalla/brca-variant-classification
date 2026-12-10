"""Step 5: probability calibration (Platt scaling and isotonic regression).
Calibrators are fit ONLY on a validation slice held out from the training genes/regions
(see splits.holdout_groups), never on the test data, and map raw model scores to
calibrated probabilities of pathogenicity."""

import numpy as np
from sklearn.linear_model import LogisticRegression


class PlattCalibrator:
    """Logistic regression on the model's decision score."""
    def fit(self, scores, y):
        self.lr = LogisticRegression(C=1e6, max_iter=1000).fit(np.asarray(scores).reshape(-1, 1), y)
        return self

    def predict(self, scores):
        return self.lr.predict_proba(np.asarray(scores).reshape(-1, 1))[:, 1]


def _pava(y, w):
    """Weighted pool-adjacent-violators: non-decreasing least-squares fit (pure NumPy)."""
    vals, wts, cnt = [], [], []
    for yi, wi in zip(y, w):
        vals.append(float(yi)); wts.append(float(wi)); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, c2 = vals.pop(), wts.pop(), cnt.pop()
            v1, w1, c1 = vals.pop(), wts.pop(), cnt.pop()
            wt = w1 + w2
            vals.append((v1 * w1 + v2 * w2) / wt); wts.append(wt); cnt.append(c1 + c2)
    return np.repeat(vals, cnt)


class IsotonicCalibrator:
    """Monotone step-function fit; more flexible than Platt but needs more validation data.
    Implemented directly (PAVA + np.interp) instead of using sklearn.isotonic.IsotonicRegression, 
    which returned NaN on one library setup."""
    def fit(self, scores, y):
        scores = np.asarray(scores, dtype=float); y = np.asarray(y, dtype=float)
        if not np.isfinite(scores).all():
            raise ValueError("isotonic calibration got non-finite scores")
        order = np.argsort(scores, kind="mergesort")
        s, yy = scores[order], y[order]
        uniq, inv = np.unique(s, return_inverse=True) # pool tied scores
        w = np.bincount(inv).astype(float)
        ybar = np.bincount(inv, weights=yy) / w
        self.x_ = uniq
        self.y_ = np.clip(_pava(ybar, w), 0.0, 1.0)
        return self

    def predict(self, scores):
        # np.interp clips to the end values outside the fitted range
        return np.interp(np.asarray(scores, dtype=float), self.x_, self.y_)


CALIBRATORS = {"platt": PlattCalibrator, "isotonic": IsotonicCalibrator}

def fit_calibrators(scores_val, y_val, kinds=("platt", "isotonic")):
    """Returns {kind: fitted calibrator}. Returns {} if the validation slice has one class
    (calibration impossible); callers should then fall back to raw probabilities."""
    if len(np.unique(y_val)) < 2:
        return {}
    return {k: CALIBRATORS[k]().fit(scores_val, y_val) for k in kinds}