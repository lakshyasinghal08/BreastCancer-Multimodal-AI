"""Cloud-portable runtime preprocessor state & held-out demo preset loader.

Allows FastAPI inference to boot identically in lightweight cloud containers (e.g. Render)
without requiring the raw multi-gigabyte ``datasets/`` directory on disk.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from src.preprocessing.tabular import TabularFeatureEncoder

from ..schemas import PresetCaseResponse


@dataclass
class TabularRuntimeBundle:
    """Pre-fitted tabular scalers and SHAP background tensors loaded from runtime artifacts."""

    clin_cols: List[str]
    clin_encoder: TabularFeatureEncoder
    clin_bg: torch.Tensor
    ehr_cols: List[str]
    ehr_brca_encoder: TabularFeatureEncoder
    ehr_brca_bg: torch.Tensor
    ehr_tcga_encoder: TabularFeatureEncoder
    ehr_tcga_bg: torch.Tensor
    rna_cols: List[str]
    rna_scaler: TabularFeatureEncoder
    rna_pca_bg: torch.Tensor


def serialize_tabular_encoder(
    encoder: TabularFeatureEncoder,
) -> tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Serialize a fitted TabularFeatureEncoder into JSON metadata + float32 arrays."""
    meta = {
        "name": encoder.name,
        "numeric_cols": list(encoder.numeric_cols),
        "categorical_cols": list(encoder.categorical_cols),
        "add_missing_indicators": bool(encoder.add_missing_indicators),
        "apply_log2p1": bool(encoder.apply_log2p1),
        "variance_threshold": float(encoder.variance_threshold),
        "kept_numeric_cols": list(encoder.kept_numeric_cols),
        "cat_vocab": {str(k): list(v) for k, v in encoder.cat_vocab.items()},
        "output_feature_names": list(encoder.output_feature_names),
    }
    arrays = {
        "medians": np.asarray(
            encoder.medians if encoder.medians is not None else np.zeros(0, dtype=np.float32),
            dtype=np.float32,
        ),
        "means": np.asarray(
            encoder.means if encoder.means is not None else np.zeros(0, dtype=np.float32),
            dtype=np.float32,
        ),
        "stds": np.asarray(
            encoder.stds if encoder.stds is not None else np.ones(0, dtype=np.float32),
            dtype=np.float32,
        ),
    }
    return meta, arrays


def deserialize_tabular_encoder(
    meta: Dict[str, Any],
    arrays: Dict[str, np.ndarray],
) -> TabularFeatureEncoder:
    """Reconstruct a fitted TabularFeatureEncoder without access to raw CSVs."""
    enc = TabularFeatureEncoder(
        name=str(meta["name"]),
        numeric_cols=list(meta["numeric_cols"]),
        categorical_cols=list(meta.get("categorical_cols") or []),
        add_missing_indicators=bool(meta.get("add_missing_indicators", False)),
        apply_log2p1=bool(meta.get("apply_log2p1", False)),
        variance_threshold=float(meta.get("variance_threshold", 0.0)),
    )
    enc.kept_numeric_cols = list(meta["kept_numeric_cols"])
    enc.cat_vocab = {str(k): list(v) for k, v in (meta.get("cat_vocab") or {}).items()}
    enc.output_feature_names = list(meta["output_feature_names"])
    enc.medians = np.asarray(arrays["medians"], dtype=np.float32)
    enc.means = np.asarray(arrays["means"], dtype=np.float32)
    enc.stds = np.asarray(arrays["stds"], dtype=np.float32)
    enc._fitted = True
    return enc


def save_tabular_runtime_artifacts(
    artifacts_dir: Path,
    *,
    clin_cols: List[str],
    clin_encoder: TabularFeatureEncoder,
    clin_bg: torch.Tensor,
    ehr_cols: List[str],
    ehr_brca_encoder: TabularFeatureEncoder,
    ehr_brca_bg: torch.Tensor,
    ehr_tcga_encoder: TabularFeatureEncoder,
    ehr_tcga_bg: torch.Tensor,
    rna_cols: List[str],
    rna_scaler: TabularFeatureEncoder,
    rna_pca_bg: torch.Tensor,
) -> None:
    """Persist fitted preprocessor state and SHAP background matrices to artifacts_dir."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    c_meta, c_arr = serialize_tabular_encoder(clin_encoder)
    eb_meta, eb_arr = serialize_tabular_encoder(ehr_brca_encoder)
    et_meta, et_arr = serialize_tabular_encoder(ehr_tcga_encoder)
    r_meta, r_arr = serialize_tabular_encoder(rna_scaler)

    meta_doc = {
        "schema_version": 1,
        "clin_cols": list(clin_cols),
        "ehr_cols": list(ehr_cols),
        "rna_cols": list(rna_cols),
        "encoders": {
            "clin_encoder": c_meta,
            "ehr_brca_encoder": eb_meta,
            "ehr_tcga_encoder": et_meta,
            "rna_scaler": r_meta,
        },
    }
    (artifacts_dir / "tabular_runtime_meta.json").write_text(
        json.dumps(meta_doc, indent=2),
        encoding="utf-8",
    )

    np.savez_compressed(
        artifacts_dir / "tabular_runtime_state.npz",
        clin_medians=c_arr["medians"],
        clin_means=c_arr["means"],
        clin_stds=c_arr["stds"],
        clin_bg=clin_bg.detach().cpu().numpy().astype(np.float32),
        ehr_brca_medians=eb_arr["medians"],
        ehr_brca_means=eb_arr["means"],
        ehr_brca_stds=eb_arr["stds"],
        ehr_brca_bg=ehr_brca_bg.detach().cpu().numpy().astype(np.float32),
        ehr_tcga_medians=et_arr["medians"],
        ehr_tcga_means=et_arr["means"],
        ehr_tcga_stds=et_arr["stds"],
        ehr_tcga_bg=ehr_tcga_bg.detach().cpu().numpy().astype(np.float32),
        rna_medians=r_arr["medians"],
        rna_means=r_arr["means"],
        rna_stds=r_arr["stds"],
        rna_pca_bg=rna_pca_bg.detach().cpu().numpy().astype(np.float32),
    )


def load_tabular_runtime_artifacts(
    artifacts_dir: Path,
    device: torch.device,
) -> TabularRuntimeBundle:
    """Load pre-fitted tabular scalers and SHAP backgrounds into target torch.device."""
    meta_path = artifacts_dir / "tabular_runtime_meta.json"
    npz_path = artifacts_dir / "tabular_runtime_state.npz"
    if not meta_path.is_file() or not npz_path.is_file():
        raise FileNotFoundError(
            f"Cloud runtime preprocessor artifacts missing under {artifacts_dir}. "
            "Run `python scripts/export_cloud_runtime_artifacts.py` locally first."
        )

    meta_doc = json.loads(meta_path.read_text(encoding="utf-8"))
    with np.load(npz_path, allow_pickle=False) as z:
        clin_enc = deserialize_tabular_encoder(
            meta_doc["encoders"]["clin_encoder"],
            {"medians": z["clin_medians"], "means": z["clin_means"], "stds": z["clin_stds"]},
        )
        ehr_brca_enc = deserialize_tabular_encoder(
            meta_doc["encoders"]["ehr_brca_encoder"],
            {
                "medians": z["ehr_brca_medians"],
                "means": z["ehr_brca_means"],
                "stds": z["ehr_brca_stds"],
            },
        )
        ehr_tcga_enc = deserialize_tabular_encoder(
            meta_doc["encoders"]["ehr_tcga_encoder"],
            {
                "medians": z["ehr_tcga_medians"],
                "means": z["ehr_tcga_means"],
                "stds": z["ehr_tcga_stds"],
            },
        )
        rna_scaler = deserialize_tabular_encoder(
            meta_doc["encoders"]["rna_scaler"],
            {"medians": z["rna_medians"], "means": z["rna_means"], "stds": z["rna_stds"]},
        )
        clin_bg = torch.from_numpy(np.asarray(z["clin_bg"], dtype=np.float32)).to(device)
        ehr_brca_bg = torch.from_numpy(np.asarray(z["ehr_brca_bg"], dtype=np.float32)).to(device)
        ehr_tcga_bg = torch.from_numpy(np.asarray(z["ehr_tcga_bg"], dtype=np.float32)).to(device)
        rna_pca_bg = torch.from_numpy(np.asarray(z["rna_pca_bg"], dtype=np.float32)).to(device)

    return TabularRuntimeBundle(
        clin_cols=list(meta_doc["clin_cols"]),
        clin_encoder=clin_enc,
        clin_bg=clin_bg,
        ehr_cols=list(meta_doc["ehr_cols"]),
        ehr_brca_encoder=ehr_brca_enc,
        ehr_brca_bg=ehr_brca_bg,
        ehr_tcga_encoder=ehr_tcga_enc,
        ehr_tcga_bg=ehr_tcga_bg,
        rna_cols=list(meta_doc["rna_cols"]),
        rna_scaler=rna_scaler,
        rna_pca_bg=rna_pca_bg,
    )


def save_cloud_presets(artifacts_dir: Path, presets: List[PresetCaseResponse]) -> None:
    """Persist held-out demo preset JSON payloads for cloud deployments without datasets/."""
    presets_dir = artifacts_dir / "presets"
    presets_dir.mkdir(parents=True, exist_ok=True)
    for preset in presets:
        (presets_dir / f"{preset.preset_id}.json").write_text(
            preset.model_dump_json(indent=2),
            encoding="utf-8",
        )


def load_cloud_preset(artifacts_dir: Path, preset_id: str) -> PresetCaseResponse | None:
    """Load an exported held-out demo preset if present."""
    preset_path = artifacts_dir / "presets" / f"{preset_id}.json"
    if not preset_path.is_file():
        return None
    return PresetCaseResponse.model_validate_json(preset_path.read_text(encoding="utf-8"))
