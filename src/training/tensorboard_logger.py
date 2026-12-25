"""TensorBoard writer with structured JSONL/NPZ telemetry fallback when tensorboard pkg is absent."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn

from src.utils.paths import ensure_dir


class TensorBoardLogger:
    """Tracks scalars, learning rates, gradients, weight stats, and feature embeddings."""

    def __init__(self, log_dir: Union[str, Path], enabled: bool = True) -> None:
        self.log_dir = ensure_dir(log_dir)
        self.enabled = bool(enabled)
        self._writer: Any = None
        self.backend = "structured_fallback"
        self._scalars_path = self.log_dir / "scalars.jsonl"
        self._hist_path = self.log_dir / "weight_grad_stats.jsonl"

        if self.enabled:
            try:
                tb_mod = importlib.import_module("torch.utils.tensorboard")
                self._writer = tb_mod.SummaryWriter(log_dir=str(self.log_dir))
                self.backend = "torch.utils.tensorboard.SummaryWriter"
            except Exception:
                self._writer = None

    def log_scalars(self, step: int, scalars: Dict[str, float]) -> None:
        """Record scalar metrics cleanly to TensorBoard (if installed) and scalars.jsonl."""
        if not self.enabled:
            return
        clean = {k: float(v) for k, v in scalars.items()}
        if self._writer is not None:
            for tag, val in clean.items():
                self._writer.add_scalar(tag, val, global_step=step)
        with open(self._scalars_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"step": int(step), "scalars": clean}) + "\n")

    def log_model_weights_and_grads(self, step: int, model: nn.Module) -> Dict[str, Dict[str, float]]:
        """Record per-parameter weight and gradient norms/stds per epoch."""
        if not self.enabled:
            return {}
        summary: Dict[str, Dict[str, float]] = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            w = param.detach().float()
            rec: Dict[str, float] = {
                "weight_mean": round(float(w.mean().item()), 6),
                "weight_std": round(float(w.std(unbiased=False).item()), 6),
                "weight_norm": round(float(w.norm(2).item()), 6),
            }
            if param.grad is not None:
                g = param.grad.detach().float()
                rec["grad_norm"] = round(float(g.norm(2).item()), 6)
                rec["grad_std"] = round(float(g.std(unbiased=False).item()), 6)
            summary[name] = rec
            if self._writer is not None:
                self._writer.add_histogram(f"weights/{name}", w.cpu().numpy(), global_step=step)
                if param.grad is not None:
                    self._writer.add_histogram(f"grads/{name}", param.grad.detach().float().cpu().numpy(), global_step=step)

        with open(self._hist_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"step": int(step), "params_tracked": len(summary), "stats": summary}) + "\n")
        return summary

    def log_embeddings(
        self,
        tag: str,
        embeddings: torch.Tensor,
        labels: List[int],
        step: int,
    ) -> Optional[Path]:
        """Persist validation feature embeddings for TensorBoard projector or post-hoc analysis."""
        if not self.enabled or embeddings.numel() == 0:
            return None
        emb_np = embeddings.detach().float().cpu().numpy()
        lbl_np = np.asarray(labels, dtype=np.int64)
        if self._writer is not None:
            try:
                self._writer.add_embedding(embeddings.detach().float().cpu(), metadata=labels, tag=tag, global_step=step)
            except Exception:
                pass
        out_path = self.log_dir / f"{tag}_step_{step:03d}.npz"
        np.savez_compressed(out_path, embeddings=emb_np, labels=lbl_np)
        return out_path

    def close(self) -> None:
        if self._writer is not None:
            self._writer.flush()
            self._writer.close()
