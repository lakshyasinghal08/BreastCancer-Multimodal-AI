"""Patient-level stratified splitting, k-fold generation, and leakage verification."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd

from src.utils.exceptions import DatasetError, ValidationError
from src.utils.paths import resolve_project_path

logger = logging.getLogger("BreastCancer-Multimodal-AI")


def stratified_patient_split(
    patients_df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[Set[str], Set[str], Set[str]]:
    """Partition unique patients into leakage-free train, validation, and test sets.

    Args:
        patients_df: DataFrame with columns 'patient_id', 'dataset_name', 'diagnosis_label'.
        train_ratio: Fraction allocated to training.
        val_ratio: Fraction allocated to validation.
        test_ratio: Fraction allocated to testing.
        seed: Deterministic random seed.

    Returns:
        Tuple of (train_patient_ids, val_patient_ids, test_patient_ids).
    """
    required_cols = {"patient_id", "dataset_name", "diagnosis_label"}
    missing = required_cols - set(patients_df.columns)
    if missing:
        raise ValidationError(f"patients_df missing required columns: {sorted(missing)}")
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-5):
        raise ValidationError(
            f"Split ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio:.4f}"
        )

    shuffled = patients_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    shuffled["strata"] = (
        shuffled["dataset_name"].astype(str) + "_" + shuffled["diagnosis_label"].astype(str)
    )

    tr_pids: list[str] = []
    va_pids: list[str] = []
    te_pids: list[str] = []

    for _, group in shuffled.groupby("strata"):
        n = len(group)
        n_tr = max(1, int(np.floor(train_ratio * n))) if n > 0 else 0
        n_va = int(np.floor(val_ratio * n))
        pids = [str(p) for p in group["patient_id"].tolist()]
        tr_pids.extend(pids[:n_tr])
        va_pids.extend(pids[n_tr : n_tr + n_va])
        te_pids.extend(pids[n_tr + n_va :])

    tr_set, va_set, te_set = set(tr_pids), set(va_pids), set(te_pids)
    verify_zero_patient_leakage(tr_set, va_set, te_set)
    return tr_set, va_set, te_set


def verify_zero_patient_leakage(
    train_ids: Iterable[str],
    val_ids: Iterable[str],
    test_ids: Iterable[str],
) -> None:
    """Assert strictly disjoint patient sets across train, validation, and test splits."""
    tr = {str(x) for x in train_ids}
    va = {str(x) for x in val_ids}
    te = {str(x) for x in test_ids}

    tr_va = tr & va
    tr_te = tr & te
    va_te = va & te
    if tr_va or tr_te or va_te:
        raise ValidationError(
            f"Patient-level leakage detected: train∩val={len(tr_va)}, "
            f"train∩test={len(tr_te)}, val∩test={len(va_te)}"
        )


def generate_kfold_manifest(
    patients_df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """Generate stratified k-fold patient partitions with overlap verification."""
    if n_splits < 2:
        raise ValidationError(f"n_splits must be >= 2, got {n_splits}")
    required_cols = {"patient_id", "dataset_name", "diagnosis_label"}
    missing = required_cols - set(patients_df.columns)
    if missing:
        raise ValidationError(f"patients_df missing required columns: {sorted(missing)}")

    rng = np.random.RandomState(seed)
    shuffled = patients_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    shuffled["strata"] = (
        shuffled["dataset_name"].astype(str) + "_" + shuffled["diagnosis_label"].astype(str)
    )

    folds: Dict[int, list[str]] = {i: [] for i in range(n_splits)}
    for _, group in shuffled.groupby("strata"):
        pids = [str(p) for p in group["patient_id"].tolist()]
        rng.shuffle(pids)
        for idx, pid in enumerate(pids):
            folds[idx % n_splits].append(pid)

    all_pids = {str(p) for p in patients_df["patient_id"]}
    manifest: Dict[str, Dict[str, Any]] = {}
    for f_idx in range(n_splits):
        val_pids = set(folds[f_idx])
        tr_pids = all_pids - val_pids
        overlap = len(val_pids & tr_pids)
        if overlap != 0:
            raise ValidationError(f"Fold {f_idx} has {overlap} overlapping patients")
        manifest[f"fold_{f_idx}"] = {
            "val_patients": sorted(val_pids),
            "train_patients": sorted(tr_pids),
            "val_patient_count": len(val_pids),
            "train_patient_count": len(tr_pids),
            "patient_overlap": overlap,
        }
    return manifest


def load_split_manifest(
    split_path: Union[str, Path],
    base_dir: Union[str, Path, None] = None,
) -> pd.DataFrame:
    """Load a Parquet or CSV split manifest from disk."""
    resolved = resolve_project_path(split_path, base_dir=base_dir)
    if not resolved.exists():
        raise DatasetError(f"Split manifest not found: {resolved}")
    if resolved.suffix.lower() == ".parquet":
        return pd.read_parquet(resolved)
    if resolved.suffix.lower() == ".csv":
        return pd.read_csv(resolved, low_memory=False)
    raise DatasetError(f"Unsupported split file format: {resolved.suffix}")


def _allocate_counts(n: int, train_ratio: float, val_ratio: float) -> Tuple[int, int, int]:
    """Deterministically allocate n patients into train, val, and test counts."""
    if n <= 0:
        return 0, 0, 0
    if n == 1:
        return 1, 0, 0
    if n == 2:
        return 1, 0, 1
    n_tr = max(1, int(round(train_ratio * n)))
    rem = n - n_tr
    n_va = max(1, int(round(val_ratio * n))) if rem >= 2 else 0
    if n_tr + n_va >= n and rem >= 1:
        n_va = max(0, rem - 1)
    n_te = n - n_tr - n_va
    return n_tr, n_va, n_te


def build_patient_split_frame(
    samples_df: pd.DataFrame,
    tcga_linkage_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Build a unique-patient table preserving cross-cohort TCGA linkage without collisions."""
    if samples_df.empty:
        raise ValidationError("samples_df cannot be empty during split construction.")
    if samples_df["patient_id"].isna().any():
        bad_ds = samples_df[samples_df["patient_id"].isna()]["dataset_name"].unique().tolist()
        raise ValidationError(
            f"Missing patient_id detected in datasets {bad_ds}; refusing silent row drop."
        )
    empty_mask = samples_df["patient_id"].astype(str).str.strip().str.lower().isin({"", "nan", "none"})
    if empty_mask.any():
        bad_ds = samples_df[empty_mask]["dataset_name"].unique().tolist()
        raise ValidationError(f"Empty/invalid patient_id strings found in {bad_ds}.")

    vgf_ehr_pids: Set[str] = set()
    vgf_svs_pids: Set[str] = set()
    if tcga_linkage_df is not None and not tcga_linkage_df.empty:
        vgf_ehr_pids = set(
            tcga_linkage_df[tcga_linkage_df["has_ehr_brca"] == 1]["patient_id"].astype(str)
        )
        vgf_svs_pids = set(
            tcga_linkage_df[tcga_linkage_df["has_svs"] == 1]["patient_id"].astype(str)
        )

    rows: List[Dict[str, Any]] = []
    for pid_raw, grp in samples_df.groupby("patient_id", sort=True):
        pid = str(pid_raw)
        ds_list = sorted({str(x) for x in grp["dataset_name"].tolist()})
        if len(ds_list) > 1 and set(ds_list) != {"EHR", "Vision_Genomic_Fusion"}:
            raise ValidationError(
                f"Unexpected cross-dataset patient ID collision for {pid!r} across {ds_list}"
            )
        primary_ds = "+".join(ds_list)
        if set(ds_list) == {"EHR", "Vision_Genomic_Fusion"}:
            strata_group = "TCGA_PAIRED_VGF_EHR"
            diag_key = "1"
        elif primary_ds == "Vision_Genomic_Fusion":
            strata_group = "Vision_Genomic_Fusion"
            diag_key = f"svs{int(pid in vgf_svs_pids)}_ehr{int(pid in vgf_ehr_pids)}"
        elif primary_ds == "Histopathology":
            pos_frac = float((grp["label"] == 1).mean())
            diag_key = "high_idc" if pos_frac >= 0.30 else ("pos_idc" if pos_frac > 0.0 else "neg_idc")
            strata_group = "Histopathology"
        elif primary_ds == "Genomic":
            diag_key = str(grp["subtype_label"].iloc[0])
            strata_group = "Genomic"
        elif primary_ds == "EHR":
            diag_key = str(int(grp["label"].iloc[0]))
            strata_group = "EHR"
        else:
            diag_key = str(int(grp["label"].max()))
            strata_group = primary_ds

        rows.append(
            {
                "patient_id": pid,
                "dataset_name": strata_group,
                "diagnosis_label": diag_key,
                "sample_count": int(len(grp)),
            }
        )
    return pd.DataFrame(rows)


def reconstruct_project_splits(
    samples_df: pd.DataFrame,
    tcga_linkage_df: Optional[pd.DataFrame] = None,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    n_folds: int = 5,
    seed: int = 42,
) -> Dict[str, Any]:
    """Reconstruct leakage-free patient-level train/val/test and k-fold splits across all datasets."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-5):
        raise ValidationError(
            f"Split ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio:.4f}"
        )

    patient_df = build_patient_split_frame(samples_df, tcga_linkage_df=tcga_linkage_df)
    patient_df = patient_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    patient_df["strata"] = patient_df["dataset_name"].astype(str) + "__" + patient_df["diagnosis_label"].astype(str)

    tr_pids: List[str] = []
    va_pids: List[str] = []
    te_pids: List[str] = []
    for _, grp in patient_df.groupby("strata", sort=True):
        pids = [str(p) for p in grp["patient_id"].tolist()]
        n_tr, n_va, _ = _allocate_counts(len(pids), train_ratio, val_ratio)
        tr_pids.extend(pids[:n_tr])
        va_pids.extend(pids[n_tr : n_tr + n_va])
        te_pids.extend(pids[n_tr + n_va :])

    tr_set, va_set, te_set = set(tr_pids), set(va_pids), set(te_pids)
    verify_zero_patient_leakage(tr_set, va_set, te_set)

    # Build deterministic k-fold assignment across all unique patients
    fold_manifest = generate_kfold_manifest(patient_df, n_splits=n_folds, seed=seed)
    pid_to_fold: Dict[str, int] = {}
    for fold_name, info in fold_manifest.items():
        fold_idx = int(fold_name.split("_")[1])
        for pid in info["val_patients"]:
            pid_to_fold[str(pid)] = fold_idx

    pid_to_split: Dict[str, str] = {}
    for pid in tr_set:
        pid_to_split[pid] = "train"
    for pid in va_set:
        pid_to_split[pid] = "validation"
    for pid in te_set:
        pid_to_split[pid] = "test"

    out_df = samples_df.copy()
    out_df["split"] = out_df["patient_id"].map(pid_to_split)
    out_df["fold"] = out_df["patient_id"].map(pid_to_fold)
    if out_df["split"].isna().any() or out_df["fold"].isna().any():
        raise ValidationError("Unmapped patients detected after split/fold assignment.")

    train_df = out_df[out_df["split"] == "train"].reset_index(drop=True)
    val_df = out_df[out_df["split"] == "validation"].reset_index(drop=True)
    test_df = out_df[out_df["split"] == "test"].reset_index(drop=True)

    # Verify per-dataset zero leakage as well
    for ds_name, ds_grp in out_df.groupby("dataset_name"):
        ds_tr = set(ds_grp[ds_grp["split"] == "train"]["patient_id"])
        ds_va = set(ds_grp[ds_grp["split"] == "validation"]["patient_id"])
        ds_te = set(ds_grp[ds_grp["split"] == "test"]["patient_id"])
        verify_zero_patient_leakage(ds_tr, ds_va, ds_te)
        logger.info(
            "Dataset %-22s split patients -> train=%d, val=%d, test=%d",
            ds_name,
            len(ds_tr),
            len(ds_va),
            len(ds_te),
        )

    summary_df = summarize_splits(out_df)
    return {
        "full_df": out_df,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "train_patients": sorted(tr_set),
        "val_patients": sorted(va_set),
        "test_patients": sorted(te_set),
        "fold_manifest": fold_manifest,
        "summary_df": summary_df,
    }


def summarize_splits(split_df: pd.DataFrame) -> pd.DataFrame:
    """Compute truthful per-dataset and per-modality split and class counts."""
    rows: List[Dict[str, Any]] = []
    for (ds_name, mod_name), grp in split_df.groupby(["dataset_name", "detected_modality"], sort=True):
        row: Dict[str, Any] = {
            "dataset_name": str(ds_name),
            "modality": str(mod_name),
            "total_patients": int(grp["patient_id"].nunique()),
            "total_samples": int(len(grp)),
        }
        for sp in ("train", "validation", "test"):
            sub = grp[grp["split"] == sp]
            row[f"{sp}_patients"] = int(sub["patient_id"].nunique())
            row[f"{sp}_samples"] = int(len(sub))
            row[f"{sp}_pos_label_1"] = int((sub["label"] == 1).sum())
            row[f"{sp}_neg_label_0"] = int((sub["label"] == 0).sum())
        rows.append(row)
    return pd.DataFrame(rows)
