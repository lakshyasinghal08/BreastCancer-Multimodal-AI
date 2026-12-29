"""Universal patient identity mapping, 7-bit modality availability masks, and genuine pairing engine."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import pandas as pd
import torch

from src.datasets.package import MODALITIES, MODALITY_INDEX
from src.utils.paths import get_project_root

logger = logging.getLogger("BreastCancer-Multimodal-AI")


@dataclass(frozen=True)
class UnifiedPatientRecord:
    """Canonical single-patient representation unifying all available modalities and binary masks."""

    patient_id: str
    datasets: Tuple[str, ...]
    diagnosis_label: int
    diagnosis_name: str
    split: str
    fold: int
    availability_mask: Tuple[int, ...]
    mammography_available: bool
    ultrasound_available: bool
    histopathology_available: bool
    mri_available: bool
    clinical_available: bool
    ehr_available: bool
    genomic_available: bool
    modality_count: int
    combination_label: str
    sample_count: int
    modality_files: Dict[str, Tuple[str, ...]] = field(default_factory=dict)

    def mask_tensor(self) -> torch.Tensor:
        """Return availability mask as float32 tensor of shape (7,) for attention masking."""
        return torch.tensor(self.availability_mask, dtype=torch.float32)

    def mask_string(self) -> str:
        """Return compact bracketed mask string e.g. '[0 0 1 1 0 1 1]'."""
        return "[" + " ".join(str(int(bit)) for bit in self.availability_mask) + "]"

    def to_dict(self) -> Dict[str, Any]:
        """Serialize patient mapping summary to flat dictionary for DataFrame/JSON export."""
        return {
            "patient_id": self.patient_id,
            "datasets": "|".join(self.datasets),
            "diagnosis_label": int(self.diagnosis_label),
            "diagnosis_name": self.diagnosis_name,
            "split": self.split,
            "fold": int(self.fold),
            "availability_mask": self.mask_string(),
            "mammography_available": bool(self.mammography_available),
            "ultrasound_available": bool(self.ultrasound_available),
            "histopathology_available": bool(self.histopathology_available),
            "mri_available": bool(self.mri_available),
            "clinical_available": bool(self.clinical_available),
            "ehr_available": bool(self.ehr_available),
            "genomic_available": bool(self.genomic_available),
            "modality_count": int(self.modality_count),
            "combination_label": self.combination_label,
            "sample_count": int(self.sample_count),
        }


def _load_tcga_rna_cnv_patients(base_dir: Path) -> set[str]:
    """Load genuine TCGA patient IDs present in RNA_CNV_ModelReady.csv."""
    rna_path = base_dir / "datasets" / "Vision_Genomic_Fusion" / "RNA_CNV_ModelReady.csv"
    if not rna_path.exists():
        return set()
    df = pd.read_csv(rna_path, usecols=lambda c: str(c).strip() in ("Patient_ID", "patient_id"))
    if df.empty:
        df_first = pd.read_csv(rna_path, usecols=[0])
        col = df_first.columns[0]
        return {str(x).strip() for x in df_first[col].dropna()}
    col = df.columns[0]
    return {str(x).strip() for x in df[col].dropna()}


def _load_ehr_brca_patients(base_dir: Path) -> set[str]:
    """Load valid non-empty TCGA patient IDs present in EHR/BRCA.csv."""
    ehr_path = base_dir / "datasets" / "EHR" / "BRCA.csv"
    if not ehr_path.exists():
        return set()
    df = pd.read_csv(ehr_path).dropna(how="all")
    col = "Patient_ID" if "Patient_ID" in df.columns else df.columns[0]
    return {str(x).strip() for x in df[col].dropna()}


class MultimodalPairingEngine:
    """Indexes every real patient across datasets into UnifiedPatientRecord and genuine k-modality groups."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        base_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        self.base_dir = Path(base_dir).resolve() if base_dir else get_project_root()
        if "is_corrupted" in manifest_df.columns:
            self.manifest = manifest_df[~manifest_df["is_corrupted"].astype(bool)].copy()
        else:
            self.manifest = manifest_df.copy()

        self.tcga_genomic_ids = _load_tcga_rna_cnv_patients(self.base_dir)
        self.ehr_brca_ids = _load_ehr_brca_patients(self.base_dir)
        self.records: Dict[str, UnifiedPatientRecord] = {}
        self._build_records()

    def _build_records(self) -> None:
        if self.manifest.empty:
            return

        work = self.manifest.copy()
        work["patient_id"] = work["patient_id"].astype(str).str.strip()
        work["modality_norm"] = work["modality"].astype(str).str.lower().str.strip()
        work["dataset_str"] = work["dataset_name"].astype(str).str.strip() if "dataset_name" in work.columns else "unknown"

        rna_rel = "datasets/Vision_Genomic_Fusion/RNA_CNV_ModelReady.csv"
        ehr_rel = "datasets/EHR/BRCA.csv"

        for pid, grp in work.groupby("patient_id", sort=True):
            pid_str = str(pid)
            mods_present = set(grp["modality_norm"].unique())
            mod_files: Dict[str, Tuple[str, ...]] = {}
            for mod_name, mod_grp in grp.groupby("modality_norm"):
                files = tuple(sorted({str(p) for p in mod_grp["file_path"].dropna()}))
                mod_files[str(mod_name)] = files

            if pid_str in self.tcga_genomic_ids and "genomic" not in mods_present:
                mods_present.add("genomic")
                mod_files["genomic"] = (rna_rel,)
            if pid_str in self.ehr_brca_ids and "ehr" not in mods_present:
                mods_present.add("ehr")
                mod_files["ehr"] = (ehr_rel,)

            mask_bits = tuple(1 if m in mods_present else 0 for m in MODALITIES)
            active_mods = [m for m, bit in zip(MODALITIES, mask_bits) if bit == 1]
            combo_label = "+".join(active_mods) if active_mods else "none"

            datasets = tuple(sorted({str(x) for x in grp["dataset_str"].unique()}))
            if pid_str in self.ehr_brca_ids and "EHR" not in datasets:
                datasets = tuple(sorted(set(datasets) | {"EHR"}))

            labels = grp["label"].dropna().astype(int).tolist() if "label" in grp.columns else [-1]
            diag_label = int(labels[0]) if labels else -1
            if "diagnosis_label" in grp.columns:
                diag_names = [str(x) for x in grp["diagnosis_label"].dropna().unique()]
                diag_name = diag_names[0] if diag_names else ("malignant" if diag_label == 1 else "benign")
            elif "subtype_label" in grp.columns:
                sub_names = [str(x) for x in grp["subtype_label"].dropna().unique()]
                diag_name = sub_names[0] if sub_names else str(diag_label)
            else:
                diag_name = "malignant" if diag_label == 1 else ("benign" if diag_label == 0 else "unknown")

            split_val = str(grp["split"].iloc[0]) if "split" in grp.columns else "train"
            fold_val = int(grp["fold"].iloc[0]) if "fold" in grp.columns else 0

            self.records[pid_str] = UnifiedPatientRecord(
                patient_id=pid_str,
                datasets=datasets,
                diagnosis_label=diag_label,
                diagnosis_name=diag_name,
                split=split_val,
                fold=fold_val,
                availability_mask=mask_bits,
                mammography_available=bool(mask_bits[MODALITY_INDEX["mammography"]]),
                ultrasound_available=bool(mask_bits[MODALITY_INDEX["ultrasound"]]),
                histopathology_available=bool(mask_bits[MODALITY_INDEX["histopathology"]]),
                mri_available=bool(mask_bits[MODALITY_INDEX["mri"]]),
                clinical_available=bool(mask_bits[MODALITY_INDEX["clinical"]]),
                ehr_available=bool(mask_bits[MODALITY_INDEX["ehr"]]),
                genomic_available=bool(mask_bits[MODALITY_INDEX["genomic"]]),
                modality_count=int(sum(mask_bits)),
                combination_label=combo_label,
                sample_count=int(len(grp)),
                modality_files=mod_files,
            )

    def all_records(self) -> List[UnifiedPatientRecord]:
        """Return deterministic list of all UnifiedPatientRecord objects."""
        return [self.records[k] for k in sorted(self.records)]

    def build_patient_mapping_table(self) -> pd.DataFrame:
        """Export full one-row-per-patient registry with availability masks and modality flags."""
        rows = [rec.to_dict() for rec in self.all_records()]
        return pd.DataFrame(rows)

    def build_combination_catalog(self) -> pd.DataFrame:
        """Summarize observed modality combinations across all k = 1..7 modality cardinalities."""
        pm_df = self.build_patient_mapping_table()
        total = max(1, len(pm_df))
        rows: List[Dict[str, Any]] = []
        if not pm_df.empty:
            grouped = (
                pm_df.groupby(["modality_count", "combination_label", "availability_mask"], as_index=False)
                .agg(
                    patient_count=("patient_id", "count"),
                    train_patients=("split", lambda s: int((s == "train").sum())),
                    val_patients=("split", lambda s: int((s == "validation").sum())),
                    test_patients=("split", lambda s: int((s == "test").sum())),
                )
                .sort_values(["modality_count", "patient_count"], ascending=[True, False])
            )
            for row in grouped.to_dict(orient="records"):
                row["percentage"] = round(100.0 * int(row["patient_count"]) / total, 4)
                row["status"] = "genuine_real_overlap"
                rows.append(row)

        observed_ks = {int(r["modality_count"]) for r in rows}
        for k in range(1, len(MODALITIES) + 1):
            if k not in observed_ks:
                rows.append(
                    {
                        "modality_count": k,
                        "combination_label": f"none_available_for_k_{k}",
                        "availability_mask": "none",
                        "patient_count": 0,
                        "train_patients": 0,
                        "val_patients": 0,
                        "test_patients": 0,
                        "percentage": 0.0,
                        "status": "no_genuine_cross_cohort_patient_linkage",
                    }
                )
        return pd.DataFrame(rows).sort_values(["modality_count", "patient_count"], ascending=[True, False]).reset_index(drop=True)

    def build_k_cardinality_summary(self) -> pd.DataFrame:
        """Return strictly verified patient counts for k = 1..7 modality cardinalities."""
        pm_df = self.build_patient_mapping_table()
        total = len(pm_df)
        out: List[Dict[str, Any]] = []
        for k in range(1, len(MODALITIES) + 1):
            sub = pm_df[pm_df["modality_count"] == k] if not pm_df.empty else pm_df
            cnt = int(len(sub))
            out.append(
                {
                    "k_modalities": k,
                    "tier_name": {
                        1: "single_modality",
                        2: "dual_modality",
                        3: "triple_modality",
                        4: "quad_modality",
                        5: "five_modality",
                        6: "six_modality",
                        7: "seven_modality",
                    }[k],
                    "patient_count": cnt,
                    "percentage": round(100.0 * cnt / max(1, total), 4),
                    "combinations": sorted(sub["combination_label"].unique().tolist()) if cnt > 0 else [],
                }
            )
        return pd.DataFrame(out)


def enrich_manifest_with_patient_masks(
    manifest_df: pd.DataFrame,
    engine: MultimodalPairingEngine,
) -> pd.DataFrame:
    """Attach canonical Diagnosis, 7-bit availability_mask, and per-modality flags onto manifest_df."""
    pm_df = engine.build_patient_mapping_table()
    if pm_df.empty or manifest_df.empty:
        return manifest_df.copy()

    cols_to_merge = [
        "patient_id",
        "availability_mask",
        "mammography_available",
        "ultrasound_available",
        "histopathology_available",
        "mri_available",
        "clinical_available",
        "ehr_available",
        "genomic_available",
        "modality_count",
    ]
    out = manifest_df.drop(columns=[c for c in cols_to_merge if c != "patient_id" and c in manifest_df.columns]).merge(
        pm_df[cols_to_merge],
        on="patient_id",
        how="left",
    )
    if "diagnosis" not in out.columns and "diagnosis_label" in out.columns:
        out["diagnosis"] = out["diagnosis_label"]
    return out
