"""Genuine PyTorch Grad-CAM hook implementation for vision encoders."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """Computes real gradient-weighted Class Activation Maps via PyTorch forward/backward hooks."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module: nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
        self._activations = output.detach()

    def _save_gradient(self, _module: nn.Module, _grad_input: tuple, grad_output: tuple) -> None:
        self._gradients = grad_output[0].detach()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_index: Optional[int] = None,
    ) -> np.ndarray:
        """Compute normalized [H, W] Grad-CAM saliency map for a single (1, C, H, W) image."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        out = self.model(input_tensor)
        logits = out[0] if isinstance(out, tuple) else (out["logits"] if isinstance(out, dict) else out)
        if logits.ndim == 1:
            score = logits[0]
        else:
            idx = int(torch.argmax(logits, dim=-1)[0].item()) if target_index is None else target_index
            score = logits[0, idx]

        score.backward()
        if self._activations is None or self._gradients is None:
            raise RuntimeError("GradCAM hooks did not capture activations or gradients.")

        weights = torch.mean(self._gradients, dim=(2, 3), keepdim=True)
        cam = torch.relu(torch.sum(weights * self._activations, dim=1, keepdim=True))
        cam = F.interpolate(
            cam, size=(input_tensor.shape[-2], input_tensor.shape[-1]), mode="bilinear", align_corners=False
        )
        cam_np = cam[0, 0].cpu().numpy()
        max_val = float(np.max(cam_np))
        if max_val > 1e-8:
            cam_np = (cam_np - float(np.min(cam_np))) / (max_val - float(np.min(cam_np)) + 1e-8)
        return cam_np.astype(np.float32)

    def close(self) -> None:
        """Release registered PyTorch hooks."""
        self._fwd_handle.remove()
        self._bwd_handle.remove()


class GradCAMPlusPlus(GradCAM):
    """Grad-CAM++ with second/third-order gradient weighting for improved localization."""

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_index: Optional[int] = None,
    ) -> np.ndarray:
        """Compute normalized [H, W] Grad-CAM++ saliency map for a single (1, C, H, W) image."""
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        out = self.model(input_tensor)
        logits = out[0] if isinstance(out, tuple) else (out["logits"] if isinstance(out, dict) else out)
        if logits.ndim == 1:
            score = logits[0]
        else:
            idx = int(torch.argmax(logits, dim=-1)[0].item()) if target_index is None else target_index
            score = logits[0, idx]

        score.backward()
        if self._activations is None or self._gradients is None:
            raise RuntimeError("GradCAM++ hooks did not capture activations or gradients.")

        grads = self._gradients
        acts = self._activations
        grads_sq = grads.pow(2)
        grads_cu = grads.pow(3)
        sum_acts = torch.sum(acts, dim=(2, 3), keepdim=True)
        denom = 2.0 * grads_sq + sum_acts * grads_cu + 1e-8
        alpha = grads_sq / denom
        pos_grads = torch.relu(grads)
        weights = torch.sum(alpha * pos_grads, dim=(2, 3), keepdim=True)

        cam = torch.relu(torch.sum(weights * acts, dim=1, keepdim=True))
        cam = F.interpolate(
            cam, size=(input_tensor.shape[-2], input_tensor.shape[-1]), mode="bilinear", align_corners=False
        )
        cam_np = cam[0, 0].cpu().numpy()
        max_val = float(np.max(cam_np))
        min_val = float(np.min(cam_np))
        if max_val - min_val > 1e-8:
            cam_np = (cam_np - min_val) / (max_val - min_val)
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np.astype(np.float32)
