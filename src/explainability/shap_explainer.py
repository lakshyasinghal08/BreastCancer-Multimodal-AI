"""Monte Carlo Shapley (Permutation SHAP) attribution engine in pure NumPy/PyTorch."""

from __future__ import annotations

from typing import Callable, Dict

import numpy as np
import torch


def compute_permutation_shap(
    predict_fn: Callable[[torch.Tensor], torch.Tensor],
    inputs: torch.Tensor,
    background: torch.Tensor,
    n_permutations: int = 32,
    seed: int = 42,
) -> np.ndarray:
    """Estimate additive Shapley values phi_{i,j} via exact feature-coalition permutations.

    For each sample x_i and random feature ordering pi, records the marginal change in
    predicted positive-class probability as features are revealed from background mean E[X].
    """
    x_np = inputs.detach().cpu().numpy().astype(np.float32)
    bg_mean = background.detach().cpu().numpy().mean(axis=0).astype(np.float32)
    n_samples, n_features = x_np.shape
    shap_vals = np.zeros((n_samples, n_features), dtype=np.float32)
    rng = np.random.RandomState(seed)

    for i in range(n_samples):
        x_row = x_np[i]
        accum = np.zeros(n_features, dtype=np.float64)
        for _ in range(n_permutations):
            perm = rng.permutation(n_features)
            # Build trajectory of (n_features + 1) masked states from all-baseline to all-input
            states = np.repeat(bg_mean[np.newaxis, :], n_features + 1, axis=0)
            cur = bg_mean.copy()
            for step_idx, feat_idx in enumerate(perm):
                cur[feat_idx] = x_row[feat_idx]
                states[step_idx + 1] = cur

            with torch.no_grad():
                preds = predict_fn(torch.from_numpy(states).to(inputs.device)).detach().cpu().numpy().reshape(-1)
            diffs = np.diff(preds)
            accum[perm] += diffs
        shap_vals[i] = (accum / float(n_permutations)).astype(np.float32)

    return shap_vals


def compute_mc_dropout_uncertainty(
    forward_prob_fn: Callable[[], np.ndarray],
    model: torch.nn.Module,
    n_passes: int = 20,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Run T stochastic forward passes with only nn.Dropout layers active in train mode."""
    was_training = model.training
    dropout_layers = [m for m in model.modules() if isinstance(m, torch.nn.Dropout)]
    prev_states = [d.training for d in dropout_layers]

    model.eval()
    for d in dropout_layers:
        d.train()

    torch.manual_seed(seed)
    all_probs = []
    try:
        with torch.no_grad():
            for _ in range(n_passes):
                all_probs.append(np.asarray(forward_prob_fn(), dtype=np.float64))
    finally:
        for d, st in zip(dropout_layers, prev_states):
            d.train(st)
        if was_training:
            model.train()

    stacked = np.stack(all_probs, axis=0)  # (T, N) positive probabilities
    mean_p = np.mean(stacked, axis=0)
    var_p = np.var(stacked, axis=0)
    std_p = np.sqrt(var_p)

    eps = 1e-8
    p_clip = np.clip(mean_p, eps, 1.0 - eps)
    predictive_entropy = -(p_clip * np.log(p_clip) + (1.0 - p_clip) * np.log(1.0 - p_clip))
    s_clip = np.clip(stacked, eps, 1.0 - eps)
    expected_entropy = np.mean(-(s_clip * np.log(s_clip) + (1.0 - s_clip) * np.log(1.0 - s_clip)), axis=0)
    mutual_info = np.maximum(0.0, predictive_entropy - expected_entropy)

    return {
        "mc_mean_prob": mean_p,
        "mc_std": std_p,
        "mc_variance": var_p,
        "predictive_entropy": predictive_entropy,
        "mutual_information": mutual_info,
    }
