"""Metrics written with row weights so that a bootstrap replicate is just a weight vector."""
import numpy as np


class Ranker:
    """Sorts scores once; then ranking metrics for any bootstrap weights cost O(n)."""

    def __init__(self, y, s):
        y, s = np.asarray(y, float), np.asarray(s, float)
        self.o = np.argsort(-s, kind="stable")
        self.y, ss = y[self.o], s[self.o]
        self.end = np.r_[np.flatnonzero(np.diff(ss)), len(ss) - 1]   # last row of each tie group

    def __call__(self, w=None, fpr=0.05):
        w = np.ones(len(self.y)) if w is None else np.asarray(w, float)[self.o]
        tp, fp = np.cumsum(w * self.y)[self.end], np.cumsum(w * (1 - self.y))[self.end]
        P, N = tp[-1], fp[-1]
        dtp, dfp = np.diff(tp, prepend=0), np.diff(fp, prepend=0)
        prec = tp / np.maximum(tp + fp, 1e-12)
        return {"pr_auc": float(np.sum(prec * dtp) / P),
                "roc_auc": float(np.sum(dfp * (tp - dtp / 2)) / (P * N)),
                "recall_at_5fpr": float(np.interp(fpr, np.r_[0, fp / N], np.r_[0, tp / P]))}


def ece(y, p, w=None, bins=20):
    """Expected calibration error with equal-count bins (rare events: equal-width bins are useless)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    w = np.ones(len(y)) if w is None else w
    b = np.empty(len(p), int)
    b[np.argsort(p, kind="stable")] = np.arange(len(p)) * bins // len(p)
    gap = np.bincount(b, w * (p - y), minlength=bins)
    return float(np.abs(gap).sum() / w.sum())


def brier(y, p, w=None):
    return float(np.average((np.asarray(p, float) - np.asarray(y, float)) ** 2, weights=w))


def cost_per_1000(y, alert, c_fn, c_review):
    y, alert = np.asarray(y), np.asarray(alert)
    return float(1000 * (c_fn * ((y == 1) & ~alert).sum() + c_review * alert.sum()) / len(y))


def threshold_at_fpr(y, p, fpr):
    return float(np.quantile(np.asarray(p)[np.asarray(y) == 0], 1 - fpr))


def best_cost_threshold(y, p, c_fn, c_review):
    """Threshold with the lowest cost on the given data (alert if p >= threshold)."""
    o = np.argsort(-np.asarray(p), kind="stable")
    ys, ps = np.asarray(y)[o], np.asarray(p)[o]
    cost = c_fn * (ys.sum() - np.r_[0, np.cumsum(ys)]) + c_review * np.arange(len(ys) + 1)
    valid = np.r_[True, np.diff(ps) != 0, True]
    k = int(np.argmin(np.where(valid, cost, np.inf)))
    return float(np.inf if k == 0 else ps[k - 1])


def boot_weights(n, b, seed=7):
    rng = np.random.default_rng(seed)
    for _ in range(b):
        yield np.bincount(rng.integers(0, n, n), minlength=n).astype(float)


def ci(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]
