"""Shared evaluation helpers."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             roc_auc_score)


def safe_auc(y, p) -> float:
    y = np.asarray(y)
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error (equal-width bins)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    err = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            err += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(err)


def reliability_curve(y, p, bins: int = 10):
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    xs, ys, ns = [], [], []
    for b in range(bins):
        m = idx == b
        if m.any():
            xs.append(p[m].mean()); ys.append(y[m].mean()); ns.append(int(m.sum()))
    return np.array(xs), np.array(ys), np.array(ns)


def best_f1_threshold(y_bad, score_bad) -> float:
    """Threshold on P(not suitable) maximizing F1 for the minority 'not suitable' class."""
    best_t, best = 0.5, -1.0
    for t in np.unique(np.quantile(score_bad, np.linspace(0.05, 0.95, 37))):
        f = f1_score(y_bad, score_bad >= t, zero_division=0)
        if f > best:
            best, best_t = f, float(t)
    return best_t


def classification_report(y, p_suit, threshold_bad: float | None = None) -> dict:
    """y = is_recommended (1 = suitable). p_suit = P(suitable)."""
    y = np.asarray(y)
    y_bad, p_bad = 1 - y, 1 - np.asarray(p_suit)
    out = {
        "auroc": safe_auc(y, p_suit),
        "pr_auc_not_suitable": float(average_precision_score(y_bad, p_bad)) if y_bad.any() else float("nan"),
        "brier": float(brier_score_loss(y, p_suit)),
        "ece": ece(y, p_suit),
        "n": int(len(y)),
    }
    if threshold_bad is not None:
        out["f1_not_suitable"] = float(f1_score(y_bad, p_bad >= threshold_bad, zero_division=0))
        out["threshold_not_suitable"] = threshold_bad
    return out
