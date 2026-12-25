"""TorchScript & ONNX expert model exporter with strict numerical parity verification."""

from __future__ import annotations

import importlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple, Union

import torch
import torch.nn as nn

from src.utils.exceptions import DeploymentError
from src.utils.export import compute_sha256, save_json
from src.utils.paths import ensure_dir


class _LogitsEmbedExportWrapper(nn.Module):
    """Normalizes single-tensor or (logits, embed) expert outputs into a 2-tensor tuple."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.model(x)
        if isinstance(out, tuple):
            return out[0], out[-1]
        return out, out


def _sample_input_for_modality(
    modality: str,
    config: Dict[str, Any],
    in_features: int | None = None,
) -> torch.Tensor:
    mod_key = modality.lower()
    if mod_key in ("mammography", "ultrasound", "histopathology", "mri"):
        img_cfg = config.get("preprocessing", {}).get("image_targets", {}).get(mod_key, {})
        size = img_cfg.get("size", [224, 224])
        ch = int(config.get("experts", {}).get(mod_key, {}).get("in_channels", 3 if mod_key == "histopathology" else 1))
        return torch.randn(2, ch, int(size[0]), int(size[1]), dtype=torch.float32)
    spec = config.get("experts", {}).get(mod_key, {})
    feat_dim = int(in_features if in_features is not None else spec.get("in_features", 30))
    return torch.randn(2, feat_dim, dtype=torch.float32)


def export_and_verify_expert(
    modality: str,
    model: nn.Module,
    config: Dict[str, Any],
    export_dir: Union[str, Path],
    in_features: int | None = None,
    tolerance: float = 1e-4,
    export_torchscript: bool = True,
    export_onnx: bool = True,
) -> Dict[str, Any]:
    """Export TorchScript (+ ONNX when supported), reload from disk, and verify numerical parity."""
    out_dir = ensure_dir(export_dir)
    model_eval = model.cpu().eval()
    wrapper = _LogitsEmbedExportWrapper(model_eval).eval()
    torch.manual_seed(int(config.get("project", {}).get("random_seed", 42)))
    sample_x = _sample_input_for_modality(modality, config=config, in_features=in_features)

    with torch.no_grad():
        ref_logits, ref_embed = wrapper(sample_x)

    report: Dict[str, Any] = {
        "modality": modality,
        "exported_at": datetime.now().isoformat(),
        "input_shape": list(sample_x.shape),
        "tolerance": float(tolerance),
        "torchscript": {"status": "skipped"},
        "onnx": {"status": "skipped"},
    }

    if export_torchscript:
        ts_path = out_dir / "model_torchscript.pt"
        traced = torch.jit.trace(wrapper, sample_x, check_trace=False)
        torch.jit.save(traced, str(ts_path))
        reloaded = torch.jit.load(str(ts_path), map_location="cpu").eval()
        with torch.no_grad():
            ts_logits, ts_embed = reloaded(sample_x)
        logit_diff = float((ref_logits - ts_logits).abs().max().item())
        embed_diff = float((ref_embed - ts_embed).abs().max().item())
        if logit_diff > tolerance or embed_diff > tolerance:
            ts_path.unlink(missing_ok=True)
            raise DeploymentError(
                f"TorchScript parity check failed for {modality}: logit_diff={logit_diff:.6e}, embed_diff={embed_diff:.6e}"
            )
        report["torchscript"] = {
            "status": "verified",
            "path": str(ts_path),
            "size_bytes": int(ts_path.stat().st_size),
            "sha256": compute_sha256(ts_path),
            "max_logit_abs_diff": round(logit_diff, 10),
            "max_embed_abs_diff": round(embed_diff, 10),
            "parity_passed": True,
        }

    if export_onnx:
        onnx_path = out_dir / "model.onnx"
        try:
            torch.onnx.export(
                wrapper,
                (sample_x,),
                str(onnx_path),
                input_names=["input"],
                output_names=["logits", "embedding"],
                dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}, "embedding": {0: "batch"}},
                opset_version=14,
                dynamo=False,
            )
            ort = importlib.import_module("onnxruntime")
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            ort_logits, ort_embed = sess.run(None, {"input": sample_x.numpy()})
            logit_diff = float((ref_logits.numpy() - ort_logits).__abs__().max())
            embed_diff = float((ref_embed.numpy() - ort_embed).__abs__().max())
            if logit_diff > tolerance or embed_diff > tolerance:
                onnx_path.unlink(missing_ok=True)
                raise DeploymentError(
                    f"ONNX parity check failed for {modality}: logit_diff={logit_diff:.6e}, embed_diff={embed_diff:.6e}"
                )
            report["onnx"] = {
                "status": "verified",
                "path": str(onnx_path),
                "size_bytes": int(onnx_path.stat().st_size),
                "sha256": compute_sha256(onnx_path),
                "max_logit_abs_diff": round(logit_diff, 10),
                "max_embed_abs_diff": round(embed_diff, 10),
                "parity_passed": True,
            }
        except DeploymentError:
            raise
        except Exception as exc:
            onnx_path.unlink(missing_ok=True)
            report["onnx"] = {
                "status": "blocked_by_environment",
                "parity_passed": False,
                "reason": f"{type(exc).__name__}: {exc}",
            }

    save_json(report, out_dir / "export_verification.json")
    _ = json
    return report
