"""Explainability hook infrastructure for downstream Grad-CAM, IG, and SHAP analysis."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


def find_target_vision_layer(model: nn.Module) -> Optional[nn.Module]:
    """Identify the final convolutional or patch stage suitable for CAM attribution hooks."""
    if hasattr(model, "get_target_cam_layer"):
        layer = getattr(model, "get_target_cam_layer")()
        if isinstance(layer, nn.Module):
            return layer
    enc = getattr(model, "encoder", model)
    if hasattr(enc, "stage3") and isinstance(getattr(enc, "stage3"), nn.Module):
        return getattr(enc, "stage3")
    last_conv: Optional[nn.Module] = None
    for mod in model.modules():
        if isinstance(mod, nn.Conv2d):
            last_conv = mod
    return last_conv


class ExplainabilityHookManager:
    """Attaches non-invasive forward activation and backward gradient hooks onto an expert."""

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None) -> None:
        self.model = model
        self.target_layer = target_layer if target_layer is not None else find_target_vision_layer(model)
        self.activations: Dict[str, torch.Tensor] = {}
        self.gradients: Dict[str, torch.Tensor] = {}
        self._handles: List[torch.utils.hooks.RemovableHandle] = []

    def attach(self) -> bool:
        """Register forward and backward hooks on the target layer if present."""
        self.detach()
        if self.target_layer is None:
            return False

        def _fwd_hook(_mod: nn.Module, _inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
            if isinstance(out, torch.Tensor):
                self.activations["target"] = out.detach()
                if out.requires_grad:
                    out.register_hook(lambda grad: self.gradients.__setitem__("target", grad.detach()))

        self._handles.append(self.target_layer.register_forward_hook(_fwd_hook))
        return True

    def prepare_input_attribution(self, x: torch.Tensor) -> torch.Tensor:
        """Clone an input tensor with requires_grad=True for Integrated Gradients or saliency."""
        return x.detach().clone().requires_grad_(True)

    def clear_buffers(self) -> None:
        self.activations.clear()
        self.gradients.clear()

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self.clear_buffers()
