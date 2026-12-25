"""Checkpoint discovery and PyTorch / TorchScript / ONNX runtime loaders."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Dict, Union

import torch
import torch.nn as nn

from src.models import BreastCancerMultimodalFusionNetwork, build_fusion_model
from src.utils.exceptions import DeploymentError
from src.utils.paths import resolve_project_path


def load_pytorch_fusion_model(
    checkpoint_path: Union[str, Path],
    config: Dict[str, Any],
    device: torch.device = torch.device("cpu"),
    weights_only: bool = True,
) -> BreastCancerMultimodalFusionNetwork:
    """Instantiate fusion network from YAML config and load weights from disk."""
    resolved = resolve_project_path(checkpoint_path)
    if not resolved.exists():
        raise DeploymentError(f"PyTorch checkpoint not found: {resolved}")

    model = build_fusion_model(config, load_pretrained_experts=False)
    try:
        payload = torch.load(resolved, map_location=device, weights_only=weights_only)
    except Exception:
        payload = torch.load(resolved, map_location=device, weights_only=False)

    sd = payload.get("model_state_dict", payload) if isinstance(payload, dict) else payload
    if not isinstance(sd, dict):
        raise DeploymentError(f"Invalid checkpoint payload in {resolved}")

    model.load_state_dict(sd, strict=False)
    model.to(device)
    model.eval()
    return model  # type: ignore[return-value]


def load_torchscript_model(
    scripted_path: Union[str, Path],
    device: torch.device = torch.device("cpu"),
) -> nn.Module:
    """Load a compiled TorchScript fusion binary."""
    resolved = resolve_project_path(scripted_path)
    if not resolved.exists():
        raise DeploymentError(f"TorchScript archive not found: {resolved}")
    module = torch.jit.load(str(resolved), map_location=device)
    module.eval()
    return module


def load_onnx_session(onnx_path: Union[str, Path]) -> Any:
    """Load an ONNX Runtime InferenceSession if onnxruntime is available."""
    resolved = resolve_project_path(onnx_path)
    if not resolved.exists():
        raise DeploymentError(f"ONNX model not found: {resolved}")
    try:
        ort = importlib.import_module("onnxruntime")
    except ImportError as exc:
        raise DeploymentError(
            "onnxruntime is required for backend='onnx' but is not installed."
        ) from exc
    return ort.InferenceSession(str(resolved), providers=["CPUExecutionProvider"])
