import numpy as np
from scipy.stats import kruskal


def holm_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Expected finite probabilities.")
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(
        p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def compare_classes(values, labels):
    values, labels = np.asarray(values, float), np.asarray(labels)
    if values.shape != labels.shape:
        raise ValueError("Values and labels must have matching shapes.")
    ok = np.isfinite(values)
    groups = [values[ok & (labels == k)] for k in np.unique(labels[ok])]
    k, n = len(groups), int(ok.sum())
    if k < 2 or n <= k:
        raise ValueError("Insufficient observations.")
    h, p = kruskal(*groups)
    return dict(H=float(h), p=float(p), eta_squared=max(0., (h-k+1)/(n-k)), n=n)
