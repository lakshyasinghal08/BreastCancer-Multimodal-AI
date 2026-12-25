"""Real multi-backend inference engine executing PyTorch, TorchScript, or ONNX models."""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Dict, Optional

import numpy as np
import torch

from src.datasets.package import MODALITIES
from src.deployment.loader import (
    load_onnx_session,
    load_pytorch_fusion_model,
    load_torchscript_model,
)
from src.utils.config import load_config
from src.utils.exceptions import DeploymentError, ValidationError
from src.utils.reproducibility import get_device

logger = logging.getLogger("BreastCancer-Multimodal-AI")


class MultimodalInferencePipeline:
    """Executes real forward passes on latent tokens or raw modality tensors."""

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        backend: Optional[str] = None,
        weights_path: Optional[str] = None,
        device: str = "cpu",
        temperature: float = 1.0,
    ) -> None:
        self.config = config if config is not None else load_config()
        dep_cfg = self.config.get("deployment", {})
        self.backend = (backend or dep_cfg.get("backend", "torchscript")).lower()
        self.device = get_device(device)
        self.temperature = max(0.05, float(temperature))
        self.latent_dim = int(self.config.get("unified_latent_dim", 128))
        self.triage_cfg = dep_cfg.get("triage", {})

        self.model: Any = None
        self.session: Any = None

        if self.backend == "torchscript":
            path = weights_path or dep_cfg.get("torchscript_checkpoint", "outputs/models/best_model_scripted.pt")
            self.model = load_torchscript_model(path, device=self.device)
        elif self.backend == "pytorch":
            path = weights_path or dep_cfg.get("pytorch_checkpoint", "outputs/models/best_model.pt")
            self.model = load_pytorch_fusion_model(path, self.config, device=self.device)
        elif self.backend == "onnx":
            path = weights_path or dep_cfg.get("onnx_checkpoint", "outputs/models/best_model.onnx")
            self.session = load_onnx_session(path)
        else:
            raise DeploymentError(f"Unsupported inference backend: {self.backend!r}")

        logger.info("Initialized inference pipeline (backend=%s, device=%s)", self.backend, self.device)

    def prepare_latent_inputs(self, latent_payload: Dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        """Validate and assemble (1, 7, d_embed) token array and (1, 7) boolean availability mask."""
        tokens = np.zeros((1, len(MODALITIES), self.latent_dim), dtype=np.float32)
        mask = np.zeros((1, len(MODALITIES)), dtype=bool)
        for idx, mod in enumerate(MODALITIES):
            if mod in latent_payload and latent_payload[mod] is not None:
                vec = np.asarray(latent_payload[mod], dtype=np.float32).reshape(-1)
                if vec.shape[0] != self.latent_dim:
                    raise ValidationError(
                        f"Modality {mod!r} latent vector must have length {self.latent_dim}, got {vec.shape[0]}"
                    )
                tokens[0, idx, :] = vec
                mask[0, idx] = True
        if not np.any(mask):
            raise ValidationError("At least one modality must be provided in payload.")
        return tokens, mask

    def _run_backend_forward(self, tokens: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if self.backend == "onnx":
            outputs = self.session.run(None, {"tokens": tokens, "mask": mask})
            return np.asarray(outputs[0], dtype=np.float64)

        tok_t = torch.from_numpy(tokens).to(self.device)
        mask_t = torch.from_numpy(mask).to(self.device)
        with torch.no_grad():
            if self.backend == "torchscript":
                out = self.model(tok_t, mask_t)
                logits = out[0] if isinstance(out, tuple) else out
            else:
                out = self.model.forward_from_latent(tok_t, mask_t)
                logits = out["logits"]
        return logits.detach().cpu().numpy().astype(np.float64)

    def predict_from_latents(self, patient_id: str, latent_payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run genuine forward pass on latent embeddings, apply calibration & compute triage."""
        t0 = time.perf_counter()
        tokens, mask = self.prepare_latent_inputs(latent_payload)
        logits = self._run_backend_forward(tokens, mask)[0]

        binary_logit = float(logits[1] - logits[0]) if logits.shape[0] == 2 else float(logits[0])
        scaled_logit = max(-30.0, min(30.0, binary_logit / self.temperature))
        prob = 1.0 / (1.0 + math.exp(-scaled_logit))

        p_clipped = max(1e-12, min(1.0 - 1e-12, prob))
        entropy = -(p_clipped * math.log2(p_clipped) + (1.0 - p_clipped) * math.log2(1.0 - p_clipped))

        low_p = float(self.triage_cfg.get("low_risk_prob_threshold", 0.10))
        low_h = float(self.triage_cfg.get("low_risk_entropy_threshold", 0.15))
        high_p = float(self.triage_cfg.get("high_risk_prob_threshold", 0.50))
        high_h = float(self.triage_cfg.get("high_risk_entropy_threshold", 0.50))

        if prob < low_p and entropy < low_h:
            tier = "Autonomous Low-Risk"
        elif prob >= high_p or entropy >= high_h:
            tier = "High Uncertainty / Complex (MDT Escalation)"
        else:
            tier = "Intermediate Uncertainty"

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "patient_id": patient_id,
            "backend": self.backend,
            "modalities_present": [MODALITIES[i] for i in range(len(MODALITIES)) if mask[0, i]],
            "raw_logit_diff": round(binary_logit, 6),
            "calibrated_probability": round(prob, 6),
            "predictive_entropy_bits": round(entropy, 6),
            "triage_tier": tier,
            "inference_time_ms": round(elapsed_ms, 3),
        }
