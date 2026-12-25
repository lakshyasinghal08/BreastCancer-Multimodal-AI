"""Pure NumPy diagnostic classification metrics and empirical bootstrap CIs."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Tuple

import numpy as np

from src.utils.exceptions import ValidationError


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    trapz_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz", None)
    if trapz_fn is not None:
        return float(trapz_fn(y, x))
    return float(np.sum(np.diff(x) * (y[:-1] + y[1:]) / 2.0))


def roc_curve_points(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ROC curve (FPR, TPR, thresholds) from ground truth labels and scores."""
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=float)
    desc_idx = np.argsort(ys, kind="mergesort")[::-1]
    ys_sorted = ys[desc_idx]
    yt_sorted = yt[desc_idx]

    distinct = np.where(np.diff(ys_sorted))[0]
    t_idxs = np.r_[distinct, yt_sorted.size - 1]
    tps = np.cumsum(yt_sorted)[t_idxs]
    fps = 1 + t_idxs - tps

    tpr = tps / tps[-1] if tps[-1] > 0 else np.zeros_like(tps, dtype=float)
    fpr = fps / fps[-1] if fps[-1] > 0 else np.zeros_like(fps, dtype=float)
    return np.r_[0.0, fpr], np.r_[0.0, tpr], np.r_[ys_sorted[0] + 1.0, ys_sorted[t_idxs]]


def precision_recall_points(
    y_true: np.ndarray, y_score: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute precision-recall curve points from ground truth labels and scores."""
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=float)
    desc_idx = np.argsort(ys, kind="mergesort")[::-1]
    ys_sorted = ys[desc_idx]
    yt_sorted = yt[desc_idx]

    distinct = np.where(np.diff(ys_sorted))[0]
    t_idxs = np.r_[distinct, yt_sorted.size - 1]
    tps = np.cumsum(yt_sorted)[t_idxs]
    fps = 1 + t_idxs - tps

    precision = np.divide(tps, tps + fps, out=np.zeros_like(tps, dtype=float), where=(tps + fps) > 0)
    recall = tps / tps[-1] if tps[-1] > 0 else np.zeros_like(tps, dtype=float)
    sl = slice(tps.size - 1, None, -1)
    return np.r_[precision[sl], 1.0], np.r_[recall[sl], 0.0], ys_sorted[t_idxs[sl]]


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute comprehensive binary diagnostic classification and calibration metrics."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    if yt.shape[0] != yp.shape[0] or yt.shape[0] == 0:
        raise ValidationError("y_true and y_prob must be non-empty arrays of identical length.")

    preds = (yp >= threshold).astype(np.int64)
    tp = int(np.sum((yt == 1) & (preds == 1)))
    tn = int(np.sum((yt == 0) & (preds == 0)))
    fp = int(np.sum((yt == 0) & (preds == 1)))
    fn = int(np.sum((yt == 1) & (preds == 0)))
    total = len(yt)

    acc = (tp + tn) / total
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    bal_acc = (rec + spec) / 2.0
    f1 = (2.0 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

    denom_mcc = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / denom_mcc if denom_mcc > 0 else 0.0

    pe = (((tp + fp) * (tp + fn)) + ((tn + fp) * (tn + fn))) / (total**2)
    kappa = (acc - pe) / (1.0 - pe) if (1.0 - pe) > 0 else 0.0

    if len(np.unique(yt)) > 1:
        fpr, tpr, _ = roc_curve_points(yt, yp)
        roc_auc = abs(_trapezoid(tpr, fpr))
        prec_c, rec_c, _ = precision_recall_points(yt, yp)
        pr_auc = abs(_trapezoid(prec_c, rec_c))
    else:
        roc_auc = 0.5
        pr_auc = float(np.mean(yt))

    brier = float(np.mean((yp - yt) ** 2))
    clipped = np.clip(yp, 1e-12, 1.0 - 1e-12)
    log_loss_val = float(-np.mean(yt * np.log(clipped) + (1.0 - yt) * np.log(1.0 - clipped)))

    return {
        "accuracy": float(acc),
        "balanced_accuracy": float(bal_acc),
        "precision": float(prec),
        "recall": float(rec),
        "sensitivity": float(rec),
        "specificity": float(spec),
        "npv": float(npv),
        "f1_score": float(f1),
        "mcc": float(mcc),
        "cohen_kappa": float(kappa),
        "roc_auc": float(roc_auc),
        "pr_auc": float(pr_auc),
        "brier_score": brier,
        "log_loss": log_loss_val,
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def compute_bootstrap_confidence_interval(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute non-parametric percentile bootstrap confidence interval."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_prob)
    point = float(metric_fn(yt, yp))
    n = len(yt)
    if n <= 1:
        return point, point, point

    rng = np.random.RandomState(seed)
    samples = []
    for _ in range(n_resamples):
        idx = rng.randint(0, n, size=n)
        if len(np.unique(yt[idx])) < 2:
            continue
        samples.append(float(metric_fn(yt[idx], yp[idx])))

    if len(samples) < 20:
        return point, point, point
    low = float(np.percentile(samples, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(samples, 100.0 * (1.0 - alpha / 2.0)))
    return point, low, high
