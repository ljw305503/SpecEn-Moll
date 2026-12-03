"""DeLong test for two correlated ROC AUCs (paired design).

Implementation follows Sun & Xu (2014), "Fast implementation of DeLong's
algorithm for comparing the areas under correlated receiver operating
characteristic curves", IEEE Signal Processing Letters 21(11):1389-1393.

Both inputs must be scored on the *same* samples and in the same order.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    dense = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        dense[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n, dtype=float)
    out[order] = dense
    return out


def _structural_components(scores: np.ndarray, labels: np.ndarray):
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    m, n = len(pos), len(neg)
    tx = np.concatenate([pos, neg])
    ty = np.concatenate([np.ones(m), np.zeros(n)])
    tx = _midrank(tx)
    ty = _midrank(ty)
    tz = _midrank(scores)
    auc = (tz[labels == 1].sum() - m * (m + 1) / 2) / (m * n)

    v01 = (tz[labels == 1] - tx[labels == 1]) / n
    v10 = 1.0 - (tz[labels == 0] - ty[labels == 0]) / m
    return auc, v01, v10


def delong_test(y_true: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray):
    """Return dict with AUCs, difference, z statistic and two-sided p value."""
    y = np.asarray(y_true).astype(int)
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if y.shape != a.shape or y.shape != b.shape:
        raise ValueError("y_true and both score vectors must have the same length")

    auc_a, v01_a, v10_a = _structural_components(a, y)
    auc_b, v01_b, v10_b = _structural_components(b, y)

    s01 = np.cov(np.vstack([v01_a, v01_b]))
    s10 = np.cov(np.vstack([v10_a, v10_b]))
    m = int((y == 1).sum())
    n = int((y == 0).sum())
    cov = s01 / m + s10 / n
    diff = auc_a - auc_b
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return {"auc_a": auc_a, "auc_b": auc_b, "diff": diff,
                "z": float("nan"), "p": 1.0, "var": var}
    z = diff / np.sqrt(var)
    p = 2 * stats.norm.sf(abs(z))
    return {"auc_a": float(auc_a), "auc_b": float(auc_b), "diff": float(diff),
            "z": float(z), "p": float(p), "var": float(var)}
