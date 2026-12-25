"""Clinically plausible imaging perturbation helpers for robustness evaluation (Track B)."""

from __future__ import annotations

import torch

from src.utils.exceptions import ValidationError


def apply_ultrasound_noise(
    tensor: torch.Tensor,
    noise_type: str,
    level: float,
    seed: int = 42,
) -> torch.Tensor:
    """Apply deterministic Gaussian, Salt-and-Pepper, or Speckle noise in [0, 1] intensity space.

    Expects normalized [-1, 1] tensors produced by ``preprocess_ultrasound_tensor`` and returns
    tensors in the same [-1, 1] normalized scale.
    """
    if level < 0.0:
        raise ValidationError(f"Noise level must be non-negative, got {level}.")
    if level == 0.0:
        return tensor.clone()

    kind = noise_type.lower().strip()
    gen = torch.Generator(device=tensor.device)
    gen.manual_seed(int(seed))

    # Convert [-1, 1] -> [0, 1] intensity range before perturbation
    x01 = torch.clamp(tensor * 0.5 + 0.5, 0.0, 1.0)
    if kind == "gaussian":
        noise = torch.randn(x01.shape, generator=gen, device=x01.device, dtype=x01.dtype) * float(level)
        perturbed = torch.clamp(x01 + noise, 0.0, 1.0)
    elif kind == "salt_pepper":
        p = min(float(level), 1.0)
        u = torch.rand(x01.shape, generator=gen, device=x01.device, dtype=x01.dtype)
        perturbed = x01.clone()
        perturbed[u < (p / 2.0)] = 0.0
        perturbed[(u >= (p / 2.0)) & (u < p)] = 1.0
    elif kind == "speckle":
        # Multiplicative speckle noise characteristic of ultrasound B-mode imaging: I' = I + I * N(0, sigma^2)
        noise = torch.randn(x01.shape, generator=gen, device=x01.device, dtype=x01.dtype) * float(level)
        perturbed = torch.clamp(x01 + x01 * noise, 0.0, 1.0)
    else:
        raise ValidationError(f"Unsupported noise_type: {noise_type!r}")

    return (perturbed - 0.5) / 0.5
