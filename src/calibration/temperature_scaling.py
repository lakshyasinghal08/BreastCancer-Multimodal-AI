"""Post-hoc temperature scaling and probabilistic calibration metrics."""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from src.utils.exceptions import ValidationError


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, float]:
    """Compute ECE, MCE, ACE, Brier Score, and Negative Log-Likelihood."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    if yt.shape[0] != yp.shape[0] or yt.shape[0] == 0:
        raise ValidationError("y_true and y_prob must be non-empty arrays of identical length.")

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    mce = 0.0
    for idx in range(n_bins):
        low, high = bin_edges[idx], bin_edges[idx + 1]
        in_bin = (yp >= low) & (yp <= high if idx == n_bins - 1 else yp < high)
        prop = float(np.mean(in_bin))
        if prop > 0.0:
            err = abs(float(np.mean(yp[in_bin])) - float(np.mean(yt[in_bin])))
            ece += err * prop
            mce = max(mce, err)

    # Adaptive Calibration Error (equal-count bins)
    order = np.argsort(yp)
    chunks = np.array_split(order, min(n_bins, len(order)))
    ace = float(
        np.mean(
            [abs(float(np.mean(yp[c])) - float(np.mean(yt[c]))) for c in chunks if len(c) > 0]
        )
    )

    brier = float(np.mean((yp - yt) ** 2))
    clipped = np.clip(yp, 1e-12, 1.0 - 1e-12)
    nll = float(-np.mean(yt * np.log(clipped) + (1.0 - yt) * np.log(1.0 - clipped)))

    return {
        "ece": float(ece),
        "mce": float(mce),
        "ace": float(ace),
        "brier_score": brier,
        "nll": nll,
    }


def reliability_curve_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return bin mean predicted confidences, empirical accuracies, and counts."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    confs, accs, counts = [], [], []
    for idx in range(n_bins):
        in_bin = (yp >= edges[idx]) & (yp <= edges[idx + 1] if idx == n_bins - 1 else yp < edges[idx + 1])
        cnt = int(np.sum(in_bin))
        counts.append(cnt)
        if cnt > 0:
            confs.append(float(np.mean(yp[in_bin])))
            accs.append(float(np.mean(yt[in_bin])))
        else:
            confs.append(float((edges[idx] + edges[idx + 1]) / 2.0))
            accs.append(0.0)
    return np.asarray(confs), np.asarray(accs), np.asarray(counts)


class TemperatureScaler:
    """Post-hoc parametric temperature scaling minimizing validation NLL."""

    def __init__(
        self,
        initial_temperature: float = 1.0,
        min_temperature: float = 0.05,
        max_temperature: float = 10.0,
    ) -> None:
        self.temperature = float(initial_temperature)
        self.min_temperature = float(min_temperature)
        self.max_temperature = float(max_temperature)

    @staticmethod
    def _binary_logits(logits: np.ndarray) -> np.ndarray:
        arr = np.asarray(logits, dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == 2:
            return arr[:, 1] - arr[:, 0]
        return arr.reshape(-1)

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        clipped = np.clip(x, -50.0, 50.0)
        return 1.0 / (1.0 + np.exp(-clipped))

    def fit(self, val_logits: np.ndarray, val_targets: np.ndarray) -> float:
        """Optimize temperature scalar T > 0 on held-out validation logits via bounded NLL minimization."""
        yt = np.asarray(val_targets, dtype=np.float64)
        z = self._binary_logits(val_logits)
        if yt.shape[0] != z.shape[0] or yt.shape[0] == 0:
            raise ValidationError("Validation logits and targets must have matching non-zero length.")

        def nll_objective(temp: float) -> float:
            probs = np.clip(self._sigmoid(z / temp), 1e-12, 1.0 - 1e-12)
            return float(-np.mean(yt * np.log(probs) + (1.0 - yt) * np.log(1.0 - probs)))

        from scipy import optimize

        res = optimize.minimize_scalar(
            nll_objective,
            bounds=(self.min_temperature, self.max_temperature),
            method="bounded",
        )
        self.temperature = float(res.x)
        return self.temperature

    def predict_proba(self, logits: np.ndarray) -> np.ndarray:
        """Apply learned temperature scaling to raw logits and return positive-class probabilities."""
        z = self._binary_logits(logits)
        return self._sigmoid(z / max(self.min_temperature, self.temperature))
