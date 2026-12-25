"""Checkpoint persistence, discovery, and SHA-256 integrity verification."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn

from src.utils.exceptions import CheckpointError
from src.utils.export import compute_sha256
from src.utils.paths import ensure_dir, resolve_project_path


class CheckpointManager:
    """Manages model checkpoints, sidecar SHA-256 manifests, and safe restoration."""

    def __init__(self, checkpoint_dir: Union[str, Path], experiment_name: str = "multimodal") -> None:
        self.checkpoint_dir = ensure_dir(resolve_project_path(checkpoint_dir))
        self.experiment_name = experiment_name

    def save_checkpoint(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional[Any] = None,
        epoch: int = 0,
        global_step: int = 0,
        metrics: Optional[Dict[str, float]] = None,
        is_best: bool = False,
        config: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Save model and training state along with a SHA-256 verification JSON."""
        filename = "best_model.pt" if is_best else f"checkpoint_epoch_{epoch:03d}.pt"
        filepath = self.checkpoint_dir / filename
        state = {
            "epoch": epoch,
            "global_step": global_step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "rng_state": torch.get_rng_state(),
            "numpy_rng_state": np.random.get_state(),
            "metrics": metrics or {},
            "config": config or {},
            "timestamp": datetime.now().isoformat(),
        }
        torch.save(state, filepath)
        latest_path = self.checkpoint_dir / "latest_checkpoint.pt"
        torch.save(state, latest_path)

        chk_hash = compute_sha256(filepath)
        meta = {
            "filepath": filepath.name,
            "sha256": chk_hash,
            "epoch": epoch,
            "global_step": global_step,
            "metrics": metrics or {},
            "timestamp": state["timestamp"],
        }
        with open(filepath.with_suffix(".json"), "w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2)
        return filepath

    def load_checkpoint(
        self,
        filepath: Union[str, Path],
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional[Any] = None,
        device: torch.device = torch.device("cpu"),
        verify_checksum: bool = True,
        weights_only: bool = False,
    ) -> Dict[str, Any]:
        """Verify checksum (if present) and restore model/optimizer state."""
        resolved = resolve_project_path(filepath)
        if not resolved.exists():
            raise CheckpointError(f"Checkpoint not found: {resolved}")

        meta_file = resolved.with_suffix(".json")
        if verify_checksum and meta_file.exists():
            with open(meta_file, "r", encoding="utf-8") as handle:
                meta = json.load(handle)
            actual = compute_sha256(resolved)
            expected = meta.get("sha256", "")
            if expected and actual != expected:
                raise CheckpointError(
                    f"Checksum mismatch for {resolved}: expected {expected}, got {actual}"
                )

        checkpoint = torch.load(resolved, map_location=device, weights_only=weights_only)
        sd = checkpoint.get("model_state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        if not isinstance(sd, dict):
            raise CheckpointError(f"Checkpoint {resolved} does not contain a state dictionary.")
        model.load_state_dict(sd)

        if isinstance(checkpoint, dict):
            if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
                scaler.load_state_dict(checkpoint["scaler_state_dict"])
            return {
                "epoch": checkpoint.get("epoch", 0),
                "global_step": checkpoint.get("global_step", 0),
                "metrics": checkpoint.get("metrics", {}),
                "config": checkpoint.get("config", {}),
            }
        return {"epoch": 0, "global_step": 0, "metrics": {}, "config": {}}


def discover_checkpoints(models_dir: Union[str, Path] = "outputs/models") -> List[Dict[str, Any]]:
    """Catalog existing .pt, .onnx, and .joblib artifacts with sizes without loading weights."""
    root = resolve_project_path(models_dir)
    if not root.exists():
        return []
    entries: List[Dict[str, Any]] = []
    for item in sorted(root.rglob("*")):
        if item.is_file() and item.suffix.lower() in {".pt", ".pth", ".onnx", ".joblib"}:
            entries.append(
                {
                    "path": item,
                    "relative_path": item.relative_to(root).as_posix(),
                    "format": item.suffix.lstrip("."),
                    "size_bytes": item.stat().st_size,
                }
            )
    return entries
