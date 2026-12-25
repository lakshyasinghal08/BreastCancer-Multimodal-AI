"""Pre-training modality audit verifying integrity, label balance, and split separation."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from src.data.splits import verify_zero_patient_leakage
from src.datasets.package import MODALITIES
from src.utils.export import save_json, save_table
from src.utils.paths import get_project_root


def run_pretraining_modality_audit(
    manifest_df: pd.DataFrame,
    base_dir: Optional[Union[str, Path]] = None,
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Audit every modality before training for quality, labels, duplicates, and split separation."""
    root = Path(base_dir).resolve() if base_dir else get_project_root()
    out_dir = Path(output_dir) if output_dir else (root / "outputs" / "phase4_experts")
    out_dir.mkdir(parents=True, exist_ok=True)

    corrupted_report = root / "outputs" / "phase3_data" / "corrupted_images_audit.json"
    corrupted_info = json.loads(corrupted_report.read_text(encoding="utf-8")) if corrupted_report.exists() else {}

    rows: List[Dict[str, Any]] = []
    valid_df = manifest_df[~manifest_df["is_corrupted"].astype(bool)].copy() if "is_corrupted" in manifest_df.columns else manifest_df.copy()

    tr_pts = set(valid_df[valid_df["split"] == "train"]["patient_id"].astype(str))
    va_pts = set(valid_df[valid_df["split"] == "validation"]["patient_id"].astype(str))
    te_pts = set(valid_df[valid_df["split"] == "test"]["patient_id"].astype(str))
    verify_zero_patient_leakage(tr_pts, va_pts, te_pts)

    for mod in MODALITIES:
        mod_all = manifest_df[manifest_df["modality"].astype(str).str.lower() == mod]
        mod_val = valid_df[valid_df["modality"].astype(str).str.lower() == mod]
        corrupted_cnt = int(mod_all["is_corrupted"].astype(bool).sum()) if "is_corrupted" in mod_all.columns else 0
        dup_files = int(mod_val.duplicated(subset=["patient_id", "file_path"]).sum()) if "file_path" in mod_val.columns else 0
        missing_lbl = int((mod_val["label"].astype(int) < 0).sum()) if "label" in mod_val.columns else 0
        pos_cnt = int((mod_val["label"].astype(int) == 1).sum())
        neg_cnt = int((mod_val["label"].astype(int) == 0).sum())

        # Check sample file existence across up to 50 deterministic files per modality
        sample_paths = mod_val["file_path"].dropna().astype(str).unique()[:50]
        missing_on_disk = sum(1 for rel in sample_paths if not (root / rel.replace("\\", "/")).exists())

        rows.append(
            {
                "modality": mod,
                "total_indexed_rows": int(len(mod_all)),
                "valid_rows": int(len(mod_val)),
                "corrupted_excluded": corrupted_cnt,
                "unique_patients": int(mod_val["patient_id"].nunique()),
                "train_rows": int((mod_val["split"] == "train").sum()),
                "val_rows": int((mod_val["split"] == "validation").sum()),
                "test_rows": int((mod_val["split"] == "test").sum()),
                "label_0_count": neg_cnt,
                "label_1_count": pos_cnt,
                "missing_or_unlabeled": missing_lbl,
                "duplicate_patient_file_rows": dup_files,
                "missing_sampled_files": int(missing_on_disk),
                "leakage_verified": True,
                "ready_for_training": missing_on_disk == 0,
            }
        )

    audit_df = pd.DataFrame(rows)
    save_table(audit_df, out_dir, "modality_pretraining_audit", formats=("csv", "md"))
    payload = {
        "generated_at": datetime.now().isoformat(),
        "zero_patient_leakage": True,
        "global_corrupted_audit_count": int(corrupted_info.get("corrupted_count", 0)),
        "modalities": rows,
    }
    save_json(payload, out_dir / "modality_pretraining_audit.json")
    return payload
