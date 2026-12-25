"""Quantitative XAI faithfulness metrics via active-modality ablation (Objective 3)."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch


def evaluate_modality_faithfulness(
    predict_prob_and_weights_fn: Callable[[torch.Tensor], Tuple[np.ndarray, np.ndarray]],
    base_mask: torch.Tensor,
    modality_names: Sequence[str],
) -> Dict[str, Any]:
    """Compute |ΔP| faithfulness when masking highest-weighted (w_max) vs lowest-weighted (w_min) modalities.

    Parameters
    ----------
    predict_prob_and_weights_fn:
        Callable mapping a boolean (N, K) modality mask tensor to ``(probs_pos, weights)``
        where ``probs_pos`` has shape ``(N,)`` and ``weights`` has shape ``(N, K)``.
    base_mask:
        Boolean tensor ``(N, K)`` indicating actually observed modalities per sample.
    modality_names:
        Ordered names matching the ``K`` columns of ``base_mask``.
    """
    mask_bool = base_mask.bool().clone()
    probs_orig, weights_orig = predict_prob_and_weights_fn(mask_bool)
    probs_orig = np.asarray(probs_orig, dtype=np.float64).reshape(-1)
    weights_orig = np.asarray(weights_orig, dtype=np.float64)

    n_samples, num_mods = mask_bool.shape
    mask_drop_max = mask_bool.clone()
    mask_drop_min = mask_bool.clone()
    eligible_indices: List[int] = []
    max_mod_names: List[str] = []
    min_mod_names: List[str] = []

    for i in range(n_samples):
        active_cols = mask_bool[i].nonzero(as_tuple=True)[0].tolist()
        if len(active_cols) < 2:
            continue
        eligible_indices.append(i)
        active_w = [(float(weights_orig[i, c]), int(c)) for c in active_cols]
        active_w.sort(key=lambda pair: pair[0])
        min_col = active_w[0][1]
        max_col = active_w[-1][1]
        mask_drop_min[i, min_col] = False
        mask_drop_max[i, max_col] = False
        max_mod_names.append(str(modality_names[max_col]))
        min_mod_names.append(str(modality_names[min_col]))

    if not eligible_indices:
        return {"rows": [], "summary": []}

    probs_drop_max, _ = predict_prob_and_weights_fn(mask_drop_max)
    probs_drop_min, _ = predict_prob_and_weights_fn(mask_drop_min)
    probs_drop_max = np.asarray(probs_drop_max, dtype=np.float64).reshape(-1)
    probs_drop_min = np.asarray(probs_drop_min, dtype=np.float64).reshape(-1)

    rows: List[Dict[str, Any]] = []
    abs_d_max: List[float] = []
    abs_d_min: List[float] = []
    flip_max = 0
    flip_min = 0

    for pos, idx in enumerate(eligible_indices):
        p0 = float(probs_orig[idx])
        p_mx = float(probs_drop_max[idx])
        p_mn = float(probs_drop_min[idx])
        d_mx = abs(p0 - p_mx)
        d_mn = abs(p0 - p_mn)
        pred0 = int(p0 >= 0.5)
        f_mx = int(int(p_mx >= 0.5) != pred0)
        f_mn = int(int(p_mn >= 0.5) != pred0)
        abs_d_max.append(d_mx)
        abs_d_min.append(d_mn)
        flip_max += f_mx
        flip_min += f_mn
        rows.append(
            {
                "sample_index": int(idx),
                "orig_prob": round(p0, 6),
                "highest_weighted_mod": max_mod_names[pos],
                "lowest_weighted_mod": min_mod_names[pos],
                "prob_after_drop_max": round(p_mx, 6),
                "prob_after_drop_min": round(p_mn, 6),
                "abs_delta_p_drop_max": round(d_mx, 6),
                "abs_delta_p_drop_min": round(d_mn, 6),
                "pred_flip_drop_max": f_mx,
                "pred_flip_drop_min": f_mn,
            }
        )

    n_elig = len(eligible_indices)
    summary = [
        {
            "perturbation": "mask_highest_weighted_modality (w_max)",
            "n_eligible": n_elig,
            "mean_abs_delta_p": round(float(np.mean(abs_d_max)), 6),
            "std_abs_delta_p": round(float(np.std(abs_d_max, ddof=1)) if n_elig > 1 else 0.0, 6),
            "median_abs_delta_p": round(float(np.median(abs_d_max)), 6),
            "decision_flip_rate_pct": round(100.0 * flip_max / n_elig, 2),
        },
        {
            "perturbation": "mask_lowest_weighted_modality (w_min)",
            "n_eligible": n_elig,
            "mean_abs_delta_p": round(float(np.mean(abs_d_min)), 6),
            "std_abs_delta_p": round(float(np.std(abs_d_min, ddof=1)) if n_elig > 1 else 0.0, 6),
            "median_abs_delta_p": round(float(np.median(abs_d_min)), 6),
            "decision_flip_rate_pct": round(100.0 * flip_min / n_elig, 2),
        },
    ]
    return {"rows": rows, "summary": summary}
