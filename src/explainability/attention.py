"""Attention-weight extraction and attention rollout for multimodal transformers."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import torch

from src.datasets.package import MODALITIES


def extract_modality_contributions(
    confidence_weights: torch.Tensor,
    modality_names: Sequence[str] = MODALITIES,
) -> Dict[str, float]:
    """Convert normalized (B, 7) confidence gate weights into mean per-modality dictionary."""
    arr = confidence_weights.detach().cpu().numpy()
    mean_w = np.mean(arr, axis=0)
    return {name: float(mean_w[idx]) for idx, name in enumerate(modality_names)}


def compute_attention_rollout(attn_weights_list: List[torch.Tensor]) -> np.ndarray:
    """Compute layer-wise attention rollout across cross-attention transformer layers."""
    if not attn_weights_list:
        raise ValueError("attn_weights_list cannot be empty.")

    seq_len = attn_weights_list[0].shape[-1]
    eye = np.eye(seq_len, dtype=np.float64)
    rollout = eye.copy()

    for layer_attn in attn_weights_list:
        # Average across batch and heads -> (S, S)
        attn = layer_attn.detach().cpu().numpy()
        while attn.ndim > 2:
            attn = np.mean(attn, axis=0)
        residual_attn = 0.5 * attn + 0.5 * eye
        row_sums = residual_attn.sum(axis=-1, keepdims=True)
        residual_attn = residual_attn / np.maximum(row_sums, 1e-8)
        rollout = residual_attn @ rollout

    return rollout
