"""Statistical significance tests for diagnostic classifiers (DeLong ROC and McNemar)."""

from __future__ import annotations

from typing import Dict

import numpy as np
from scipy import stats

from src.utils.exceptions import ValidationError


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    sorted_x = x[order]
    n = len(x)
    midranks = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        midranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    result = np.empty(n, dtype=float)
    result[order] = midranks
    return result


def _fast_delong(predictions_sorted_transposed: np.ndarray, label_1_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Sun & Xu (2014) fast DeLong AUC and covariance estimator."""
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    k = predictions_sorted_transposed.shape[0]
    tx = np.empty((k, m), dtype=float)
    ty = np.empty((k, n), dtype=float)
    tz = np.empty((k, m + n), dtype=float)

    for r in range(k):
        tx[r, :] = _compute_midrank(predictions_sorted_transposed[r, :m])
        ty[r, :] = _compute_midrank(predictions_sorted_transposed[r, m:])
        tz[r, :] = _compute_midrank(predictions_sorted_transposed[r, :])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delong_cov = sx / m + sy / n
    return aucs, delong_cov


def delong_roc_test(
    y_true: np.ndarray,
    preds_a: np.ndarray,
    preds_b: np.ndarray,
) -> Dict[str, float]:
    """Paired two-sided DeLong test comparing ROC-AUC of two predictors on identical samples."""
    yt = np.asarray(y_true, dtype=int)
    pa = np.asarray(preds_a, dtype=float)
    pb = np.asarray(preds_b, dtype=float)
    if not (yt.shape == pa.shape == pb.shape):
        raise ValidationError("y_true, preds_a, and preds_b must share identical shapes.")
    if len(np.unique(yt)) != 2:
        raise ValidationError("DeLong test requires binary targets containing both classes.")

    pos_idx = np.where(yt == 1)[0]
    neg_idx = np.where(yt == 0)[0]
    order = np.concatenate([pos_idx, neg_idx])
    stacked = np.vstack([pa[order], pb[order]])

    aucs, cov = _fast_delong(stacked, len(pos_idx))
    diff = float(aucs[0] - aucs[1])
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 1e-15:
        return {"auc_a": float(aucs[0]), "auc_b": float(aucs[1]), "delta_auc": diff, "z_stat": 0.0, "p_value": 1.0}

    z_stat = diff / np.sqrt(var)
    p_value = float(2.0 * stats.norm.sf(abs(z_stat)))
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "delta_auc": diff,
        "z_stat": float(z_stat),
        "p_value": p_value,
    }


def mcnemar_test(
    y_true: np.ndarray,
    binary_preds_a: np.ndarray,
    binary_preds_b: np.ndarray,
    continuity_correction: bool = True,
) -> Dict[str, float]:
    """Paired McNemar test on discordant classification errors."""
    yt = np.asarray(y_true, dtype=int)
    ca = np.asarray(binary_preds_a, dtype=int) == yt
    cb = np.asarray(binary_preds_b, dtype=int) == yt

    n01 = int(np.sum((~ca) & cb))
    n10 = int(np.sum(ca & (~cb)))
    discordant = n01 + n10
    if discordant == 0:
        return {"n01": 0.0, "n10": 0.0, "chi2": 0.0, "p_value": 1.0}

    num = max(0.0, abs(n01 - n10) - (1.0 if continuity_correction else 0.0))
    chi2 = float((num**2) / discordant)
    p_val = float(stats.chi2.sf(chi2, df=1))
    return {"n01": float(n01), "n10": float(n10), "chi2": chi2, "p_value": p_val}
