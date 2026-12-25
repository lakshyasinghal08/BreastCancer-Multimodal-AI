"""Real Riemann-sum Integrated Gradients attribution for tabular/vector inputs."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import torch


def compute_integrated_gradients(
    forward_fn: Callable[[torch.Tensor], torch.Tensor],
    inputs: torch.Tensor,
    baseline: Optional[torch.Tensor] = None,
    target_class: int = 1,
    steps: int = 50,
) -> np.ndarray:
    """Compute axiomatic Integrated Gradients attributions along linear interpolation path."""
    if baseline is None:
        baseline = torch.zeros_like(inputs)

    alphas = torch.linspace(0.0, 1.0, steps + 1, device=inputs.device, dtype=inputs.dtype)
    total_grads = torch.zeros_like(inputs)

    for alpha in alphas:
        interpolated = (baseline + alpha * (inputs - baseline)).detach().requires_grad_(True)
        logits = forward_fn(interpolated)
        score = logits[:, target_class].sum() if logits.ndim == 2 and logits.shape[1] > 1 else logits.sum()
        grad = torch.autograd.grad(score, interpolated)[0]
        total_grads += grad.detach()

    avg_grads = total_grads / float(len(alphas))
    attributions = (inputs.detach() - baseline) * avg_grads
    return attributions.cpu().numpy()
