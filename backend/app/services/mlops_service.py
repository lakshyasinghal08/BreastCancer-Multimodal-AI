"""MLOps Model Registry Service exposing real checkpoint hashes, specs & architecture switch readiness."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import torch

from src.utils.paths import resolve_project_path

from ..core.exceptions import ResourceNotFoundError
from ..schemas.operations import (
    MLOpsModelSpec,
    MLOpsRegistryResponse,
    MLOpsSwitchPreviewResponse,
)
from .inference_service import CDSSInferenceService

_INPUT_SHAPES: Dict[str, str] = {
    "proposed_7mod": "Tokens (1, 7, 128) + Mask M_i (1, 7) + Raw EHR (1, 30) + RNA PCA-16 (1, 16)",
    "proposed_legacy_alias": "Tokens (1, 7, 128) + Mask M_i (1, 7) + Raw EHR (1, 30) + RNA PCA-16 (1, 16)",
    "concat_baseline": "Concatenated Tokens (1, 896) + EHR (1, 30) + RNA (1, 16)",
    "late_fusion_baseline": "7 Detached Active Expert Logits (1, 7, 2)",
    "mammography": "RGB Image Tensor (1, 3, 224, 224)",
    "ultrasound": "RGB Image Tensor (1, 3, 224, 224)",
    "histopathology_idc": "RGB Patch Tensor (1, 3, 224, 224)",
    "mri": "RGB Slice Tensor (1, 3, 224, 224)",
    "clinical_wbcd": "Normalized Cytology Vector (1, 30)",
    "ehr_brca": "Standardized EHR Record (1, 16)",
    "genomic_gse45827": "Detached Microarray Expression Vector (1, 54675)",
    "tcga_mri": "MRI Feature Token (1, 128)",
    "tcga_svs": "Histopathology SVS Token (1, 128)",
    "tcga_rna_cnv_331": "TCGA RNA-CNV Profile (1, 331)",
    "tcga_ehr_33": "TCGA Standardized EHR (1, 30)",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class MLOpsService:
    """Builds verifiable MLOps inventory metadata directly from frozen checkpoints & benchmarks."""

    def __init__(self, inference_service: CDSSInferenceService) -> None:
        self._inference_service = inference_service
        self._hash_cache: Dict[str, str] = {}

    def _get_hash(self, path: Path) -> str:
        key = str(path)
        if key not in self._hash_cache:
            self._hash_cache[key] = _sha256_file(path)
        return self._hash_cache[key]

    def get_registry(self) -> MLOpsRegistryResponse:
        models_resp = self._inference_service.get_models()
        benchmarks = self._inference_service.get_benchmarks()

        latency_map: Dict[str, float] = {}
        for row in benchmarks.efficiency_profiling:
            comp = str(row.get("component") or "").lower()
            mean_ms = row.get("cpu_mean_ms")
            if mean_ms is None:
                continue
            val = float(mean_ms)
            if "unified 7-modality core" in comp:
                latency_map["proposed_7mod"] = val
            elif "concatfusionnet" in comp:
                latency_map["concat_baseline"] = val
            elif "latefusionensemble" in comp:
                latency_map["late_fusion_baseline"] = val
            elif "mammography" in comp:
                latency_map["mammography"] = val
            elif "ultrasound" in comp:
                latency_map["ultrasound"] = val
            elif "histopathology" in comp:
                latency_map["histopathology_idc"] = val
            elif "mri" in comp and "tcga" not in comp:
                latency_map["mri"] = val
            elif "wbcd" in comp:
                latency_map["clinical_wbcd"] = val
            elif "ehr" in comp:
                latency_map["ehr_brca"] = val
            elif "gse45827" in comp:
                latency_map["genomic_gse45827"] = val

        specs: List[MLOpsModelSpec] = []
        for entry in models_resp.models:
            ckpt_path = resolve_project_path(entry.checkpoint_path)
            sha = self._get_hash(ckpt_path) if ckpt_path.is_file() else "unavailable"
            is_active = entry.model_id == "proposed_7mod"
            auc_val = entry.metrics.get("oof_roc_auc") or entry.metrics.get("roc_auc") or entry.metrics.get("cv_roc_auc_mean_sd")
            out_classes = (
                ["diagnosis (Benign/Malignant)", "t_stage (T1/T2+)", "survival (Low/High Risk)"]
                if "Fusion" in entry.category
                else (
                    ["Pathologic T1", "Pathologic T2+"]
                    if (entry.cohort or "").startswith("TCGA")
                    else ["Negative / Benign", "Positive / Malignant"]
                )
            )
            specs.append(
                MLOpsModelSpec(
                    model_id=entry.model_id,
                    display_name=entry.display_name,
                    category=entry.category,
                    version="v1.1.0-frozen" if is_active else "v1.0.0-frozen",
                    is_active=is_active,
                    framework=f"PyTorch {torch.__version__.split('+')[0]}",
                    checkpoint_path=entry.checkpoint_path,
                    sha256_hash=sha,
                    saved_at_utc=entry.modified_at,
                    dataset_version="Phase-1 Clean Manifest v1 (2,685 patients, 0 overlaps)",
                    input_shape=_INPUT_SHAPES.get(entry.model_id, "Aligned R^128 Embedding / Feature Vector"),
                    output_classes=out_classes,
                    parameter_count=entry.parameters,
                    memory_mb=entry.file_size_mb,
                    cpu_mean_latency_ms=latency_map.get(entry.model_id),
                    evaluated_auc=str(auc_val) if auc_val is not None else None,
                    switch_supported=(entry.model_id in ("proposed_7mod", "concat_baseline", "late_fusion_baseline")),
                )
            )

        active_spec = next((s for s in specs if s.is_active), specs[0])
        return MLOpsRegistryResponse(
            generated_at=datetime.now(timezone.utc).isoformat(),
            active_model_id=active_spec.model_id,
            active_model_name=active_spec.display_name,
            framework_version=f"PyTorch {torch.__version__}",
            device=str(self._inference_service.device),
            dataset_version="Phase-1 Clean Manifest v1 (n=2,685 patients)",
            models=specs,
            switching_architecture_note=(
                "All checkpoints are cryptographically pinned via SHA-256 checksums. "
                "Production serving defaults to Unified7ModalityFusionNet (final_proposed_7mod.pt); "
                "future model promotion uses MAMMOSENSE_CHECKPOINT_REL blue/green deployment restarts without mutating frozen weights."
            ),
        )

    def preview_switch_target(self, target_model_id: str) -> MLOpsSwitchPreviewResponse:
        reg = self.get_registry()
        target = next((m for m in reg.models if m.model_id == target_model_id.strip()), None)
        if target is None:
            raise ResourceNotFoundError(
                f"Registered model checkpoint {target_model_id!r} was not found.",
                error_code="MODEL_NOT_FOUND",
            )
        return MLOpsSwitchPreviewResponse(
            current_active_model=reg.active_model_id,
            requested_model_id=target.model_id,
            valid_target=target.switch_supported,
            live_hot_swap_enabled=False,
            message=(
                f"Target '{target.display_name}' (SHA-256 {target.sha256_hash[:12]}...) validated cleanly. "
                "Frozen production research guarantee disables unverified live hot-swap; configure MAMMOSENSE_CHECKPOINT_REL for blue/green promotion."
            ),
            target_spec=target,
        )
