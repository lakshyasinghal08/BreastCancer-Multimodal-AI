"""Phase 1: 7-Modality Data Audit, Alignment, Exclusion Logging & Leak-Free Manifest Lock."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.splits import verify_zero_patient_leakage
from src.utils.config import load_config
from src.utils.export import save_json, save_table
from src.utils.logging import setup_logging_from_config
from src.utils.paths import ensure_dir, resolve_project_path


MODALITIES_7: Tuple[str, ...] = (
    "mammography",
    "ultrasound",
    "histopathology",
    "mri",
    "clinical",
    "ehr",
    "genomic",
)


def _audit_image_directory(
    directory: Path,
    dataset_name: str,
    modality: str,
    exts: Tuple[str, ...] = (".png", ".jpg", ".jpeg"),
) -> Tuple[int, List[Dict[str, Any]]]:
    """Scan all image files in a directory with PIL.Image.verify() and log unreadable assets."""
    total_scanned = 0
    excluded: List[Dict[str, Any]] = []
    if not directory.exists():
        return 0, excluded

    for p in sorted(directory.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        total_scanned += 1
        rel = p.relative_to(ROOT_DIR).as_posix()
        if p.stat().st_size == 0:
            excluded.append(
                {
                    "dataset_name": dataset_name,
                    "modality": modality,
                    "patient_id": p.stem,
                    "exclusion_reason": "zero_byte_file",
                    "file_or_source_location": rel,
                    "detail": "File size is 0 bytes",
                }
            )
            continue
        try:
            with Image.open(p) as img:
                img.verify()
        except Exception as exc:
            excluded.append(
                {
                    "dataset_name": dataset_name,
                    "modality": modality,
                    "patient_id": p.stem,
                    "exclusion_reason": "corrupted_unreadable_image",
                    "file_or_source_location": rel,
                    "detail": f"{type(exc).__name__}: {exc}",
                }
            )
    return total_scanned, excluded


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Execute Phase 1 7-modality audit and leak-free lock.")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    setup_logging_from_config(config)

    out_dir = ensure_dir(resolve_project_path("outputs/final_experiments"))
    manifest_path = resolve_project_path("outputs/tables/curated_master_manifest.parquet")
    manifest_df = pd.read_parquet(manifest_path)

    # ------------------------------------------------------------------
    # 1. Namespaced Patient ID Verification & Numeric Collision Proof
    # ------------------------------------------------------------------
    expected_prefixes = {
        ("CBIS-DDSM", "mammography"): ("CBIS_P_",),
        ("Dataset_BUSI_with_GT", "ultrasound"): ("BUSI_",),
        ("Histopathology", "histopathology"): ("HISTO_",),
        ("Vision_Genomic_Fusion", "histopathology"): ("TCGA-",),
        ("Vision_Genomic_Fusion", "mri"): ("TCGA-",),
        ("Clinical", "clinical"): ("CLIN_",),
        ("EHR", "ehr"): ("TCGA-",),
        ("Genomic", "genomic"): ("GSE_",),
    }
    for (ds_name, mod), prefixes in expected_prefixes.items():
        sub_pids = manifest_df[
            (manifest_df["dataset_name"] == ds_name) & (manifest_df["modality"] == mod)
        ]["patient_id"].astype(str)
        if not sub_pids.apply(lambda x: any(x.startswith(pfx) for pfx in prefixes)).all():
            raise AssertionError(f"Namespace prefix violation in {(ds_name, mod)}")

    clin_raw = set(manifest_df[manifest_df["dataset_name"] == "Clinical"]["raw_patient_id"].astype(str))
    histo_raw = set(manifest_df[manifest_df["dataset_name"] == "Histopathology"]["raw_patient_id"].astype(str))
    raw_collisions_prevented = sorted(clin_raw & histo_raw)

    clin_ns = set(manifest_df[manifest_df["dataset_name"] == "Clinical"]["patient_id"].astype(str))
    histo_ns = set(manifest_df[manifest_df["dataset_name"] == "Histopathology"]["patient_id"].astype(str))
    cbis_ns = set(manifest_df[manifest_df["dataset_name"] == "CBIS-DDSM"]["patient_id"].astype(str))
    busi_ns = set(manifest_df[manifest_df["dataset_name"] == "Dataset_BUSI_with_GT"]["patient_id"].astype(str))
    gse_ns = set(manifest_df[manifest_df["dataset_name"] == "Genomic"]["patient_id"].astype(str))
    tcga_ns = set(manifest_df[manifest_df["patient_id"].astype(str).str.startswith("TCGA-")]["patient_id"].astype(str))

    non_tcga_sets = [("CBIS", cbis_ns), ("BUSI", busi_ns), ("HISTO", histo_ns), ("CLIN", clin_ns), ("GSE", gse_ns), ("TCGA", tcga_ns)]
    for i in range(len(non_tcga_sets)):
        for j in range(i + 1, len(non_tcga_sets)):
            n1, s1 = non_tcga_sets[i]
            n2, s2 = non_tcga_sets[j]
            overlap = s1 & s2
            assert len(overlap) == 0, f"Unexpected cross-cohort ID collision between {n1} and {n2}: {overlap}"

    # ------------------------------------------------------------------
    # 2. Corrupted Asset, Blank Row & Cell-Line Exclusion Audit
    # ------------------------------------------------------------------
    excluded_rows: List[Dict[str, Any]] = []

    # 2a. Verify CBIS-DDSM PNG/JPG files directly on disk
    cbis_scanned, cbis_bad = _audit_image_directory(resolve_project_path("datasets/CBIS-DDSM"), "CBIS-DDSM", "mammography")
    excluded_rows.extend(cbis_bad)

    # 2b. Verify BUSI Ultrasound files directly on disk
    busi_scanned, busi_bad = _audit_image_directory(resolve_project_path("datasets/Dataset_BUSI_with_GT"), "Dataset_BUSI_with_GT", "ultrasound")
    excluded_rows.extend(busi_bad)

    # 2c. Verify flagged corrupted rows in curated_master_manifest.parquet (e.g., TCGA MRI JPEGs)
    corrupt_m = manifest_df[manifest_df["is_corrupted"].astype(bool)].copy()
    for _, row in corrupt_m.iterrows():
        fp = resolve_project_path(str(row["file_path"]))
        err_detail = "Flagged unreadable/corrupted in manifest"
        try:
            with Image.open(fp) as im:
                im.verify()
        except Exception as exc:
            err_detail = f"{type(exc).__name__}: {exc}"
        excluded_rows.append(
            {
                "dataset_name": str(row["dataset_name"]),
                "modality": str(row["modality"]),
                "patient_id": str(row["patient_id"]),
                "exclusion_reason": "corrupted_unreadable_image",
                "file_or_source_location": str(row["file_path"]),
                "detail": err_detail,
            }
        )

    # 2d. Verify EHR/BRCA.csv blank all-NaN rows and missing Patient_Status rows
    ehr_csv_path = resolve_project_path("datasets/EHR/BRCA.csv")
    ehr_raw = pd.read_csv(ehr_csv_path)
    for r_idx in ehr_raw[ehr_raw.isna().all(axis=1)].index.tolist():
        excluded_rows.append(
            {
                "dataset_name": "EHR",
                "modality": "ehr",
                "patient_id": f"BRCA_ROW_{int(r_idx)}",
                "exclusion_reason": "blank_all_nan_row",
                "file_or_source_location": f"datasets/EHR/BRCA.csv#row={int(r_idx) + 2}",
                "detail": "All columns NaN in BRCA.csv",
            }
        )
    ehr_nonblank = ehr_raw[~ehr_raw.isna().all(axis=1)].copy()
    for r_idx, row in ehr_nonblank[ehr_nonblank["Patient_Status"].isna()].iterrows():
        excluded_rows.append(
            {
                "dataset_name": "EHR",
                "modality": "ehr",
                "patient_id": str(row["Patient_ID"]).strip(),
                "exclusion_reason": "missing_survival_target",
                "file_or_source_location": f"datasets/EHR/BRCA.csv#row={int(r_idx) + 2}",
                "detail": "Missing Patient_Status (excluded from survival supervision; retained for missing-indicator/feature pairing if TCGA-122)",
            }
        )

    # 2e. Verify GSE45827 cell_line exclusions
    gse_raw = pd.read_csv(resolve_project_path("datasets/Genomic/Breast_GSE45827.csv"), usecols=["samples", "type"])
    for r_idx, row in gse_raw[gse_raw["type"].astype(str) == "cell_line"].iterrows():
        excluded_rows.append(
            {
                "dataset_name": "Genomic",
                "modality": "genomic",
                "patient_id": f"GSE_{int(row['samples'])}",
                "exclusion_reason": "excluded_cell_line_control",
                "file_or_source_location": f"datasets/Genomic/Breast_GSE45827.csv#row={int(r_idx) + 2}",
                "detail": "Non-patient breast cancer cell line excluded from clinical tumor-vs-normal modeling",
            }
        )

    excl_df = pd.DataFrame(excluded_rows)
    save_table(excl_df, out_dir, "phase1_excluded_files_log", formats=("csv",))

    # ------------------------------------------------------------------
    # 3. 7-Bit Binary Availability Mask M_i & Task Tags Across Clean Cohort
    # ------------------------------------------------------------------
    clean_df = manifest_df[~manifest_df["is_corrupted"].astype(bool) & ~manifest_df["is_cell_line"].astype(bool)].copy()

    # Patient-level 7-bit presence directly from verified readable/non-cell-line records
    avail_cols = [
        ("mammography", "m_mammo"),
        ("ultrasound", "m_us"),
        ("histopathology", "m_histo"),
        ("mri", "m_mri"),
        ("clinical", "m_clin"),
        ("ehr", "m_ehr"),
        ("genomic", "m_genomic"),
    ]
    tcga_splits = pd.read_parquet(resolve_project_path("outputs/splits/tcga_paired_multimodal_splits.parquet"))
    tcga_122_set = set(tcga_splits["patient_id"].astype(str).tolist())
    rna_tcga = pd.read_csv(resolve_project_path("datasets/Vision_Genomic_Fusion/RNA_CNV_ModelReady.csv"), usecols=["Patient_ID"])
    tcga_rna_set = set(rna_tcga["Patient_ID"].astype(str).str.strip().tolist())
    ehr_valid_pids = set(ehr_nonblank["Patient_ID"].astype(str).str.strip().tolist())
    ehr_labeled_pids = set(ehr_nonblank[ehr_nonblank["Patient_Status"].notna()]["Patient_ID"].astype(str).str.strip().tolist())

    # Aggregate unique patients from clean_df
    pat_mods = clean_df.groupby("patient_id")["modality"].apply(lambda s: set(s.astype(str).str.lower())).to_dict()
    pat_splits = clean_df.groupby("patient_id")["split"].first().to_dict()
    pat_records: List[Dict[str, Any]] = []
    for pid in sorted(pat_mods.keys()):
        mods = set(pat_mods[pid])
        # TCGA-122 genomic bit includes RNA_CNV-331 verified on disk
        if pid in tcga_rna_set:
            mods.add("genomic")
        bits = [int(m in mods) for m, _ in avail_cols]
        tasks = []
        if any(pid.startswith(p) for p in ("CBIS_P_", "BUSI_", "HISTO_", "CLIN_", "GSE_")):
            tasks.append("diagnosis")
        if pid in tcga_122_set:
            tasks.append("t_stage")
        if pid in ehr_labeled_pids:
            tasks.append("survival")
        task_tag = "+".join(tasks) if tasks else "unlabeled"

        pat_records.append(
            {
                "patient_id": pid,
                "m_mammo": bits[0],
                "m_us": bits[1],
                "m_histo": bits[2],
                "m_mri": bits[3],
                "m_clin": bits[4],
                "m_ehr": bits[5],
                "m_genomic": bits[6],
                "availability_mask_7bit": "".join(str(b) for b in bits),
                "modality_cardinality_k": int(sum(bits)),
                "task_type": task_tag,
                "split": pat_splits[pid],
                "ehr_has_survival_label": pid in ehr_labeled_pids,
                "ehr_on_disk": pid in ehr_valid_pids,
            }
        )
    pat_df = pd.DataFrame(pat_records)
    pat_df.to_parquet(out_dir / "phase1_patient_availability_index.parquet", index=False)

    # ------------------------------------------------------------------
    # 4. Zero-Leakage Split Assertions
    # ------------------------------------------------------------------
    tr_df = pd.read_parquet(resolve_project_path("outputs/splits/train.parquet"))
    va_df = pd.read_parquet(resolve_project_path("outputs/splits/validation.parquet"))
    te_df = pd.read_parquet(resolve_project_path("outputs/splits/test.parquet"))

    tr_ids = set(tr_df["patient_id"].astype(str))
    va_ids = set(va_df["patient_id"].astype(str))
    te_ids = set(te_df["patient_id"].astype(str))
    assert tr_ids & va_ids == set(), "Leakage: train & val overlap!"
    assert tr_ids & te_ids == set(), "Leakage: train & test overlap!"
    assert va_ids & te_ids == set(), "Leakage: val & test overlap!"
    verify_zero_patient_leakage(list(tr_ids), list(va_ids), list(te_ids))

    # 5-fold TCGA-BRCA CV disjointness
    assert len(tcga_splits) == 122 and tcga_splits["patient_id"].nunique() == 122
    fold_sets = [set(tcga_splits[tcga_splits["fold"] == f]["patient_id"].astype(str)) for f in range(5)]
    for i in range(5):
        for j in range(i + 1, 5):
            assert fold_sets[i] & fold_sets[j] == set(), f"TCGA fold leakage between fold {i} and {j}"

    # ------------------------------------------------------------------
    # 5. Export Summary Tables
    # ------------------------------------------------------------------
    summary_rows: List[Dict[str, Any]] = []
    mod_task_map = {
        "mammography": "diagnosis (Benign vs Malignant)",
        "ultrasound": "diagnosis (Benign vs Malignant)",
        "histopathology": "diagnosis (IDC) + t_stage (TCGA SVS)",
        "mri": "t_stage (TCGA T1 vs T2+)",
        "clinical": "diagnosis (WBCD Benign vs Malignant)",
        "ehr": "survival (BRCA Alive vs Dead) + t_stage (TCGA-47 overlap)",
        "genomic": "diagnosis (GSE45827) + t_stage (TCGA RNA_CNV-331)",
    }
    for mod, col in avail_cols:
        sub_c = clean_df[clean_df["modality"] == mod]
        n_pats = int(pat_df[col].sum())
        summary_rows.append(
            {
                "section": "modality_breakdown",
                "key": mod,
                "task_type": mod_task_map[mod],
                "unique_patients_clean": n_pats,
                "readable_samples_clean": int(len(sub_c)),
                "train_patients": int(pat_df[(pat_df[col] == 1) & (pat_df["split"] == "train")].shape[0]),
                "val_patients": int(pat_df[(pat_df[col] == 1) & (pat_df["split"] == "validation")].shape[0]),
                "test_patients": int(pat_df[(pat_df[col] == 1) & (pat_df["split"] == "test")].shape[0]),
                "note": "7-bit mask verified on disk",
            }
        )

    card_counts = pat_df["modality_cardinality_k"].value_counts().to_dict()
    for k in range(1, 8):
        summary_rows.append(
            {
                "section": "pairing_cardinality",
                "key": f"k={k}",
                "task_type": "all_cohorts" if k == 1 else "tcga_paired_cohort",
                "unique_patients_clean": int(card_counts.get(k, 0)),
                "readable_samples_clean": int(card_counts.get(k, 0)),
                "train_patients": int(pat_df[(pat_df["modality_cardinality_k"] == k) & (pat_df["split"] == "train")].shape[0]),
                "val_patients": int(pat_df[(pat_df["modality_cardinality_k"] == k) & (pat_df["split"] == "validation")].shape[0]),
                "test_patients": int(pat_df[(pat_df["modality_cardinality_k"] == k) & (pat_df["split"] == "test")].shape[0]),
                "note": f"Patients with exactly {k} active modalities",
            }
        )

    summary_rows.append(
        {
            "section": "leakage_verification",
            "key": "global_split_70_15_15_and_tcga_5fold",
            "task_type": "diagnosis+t_stage+survival",
            "unique_patients_clean": int(len(pat_df)),
            "readable_samples_clean": int(len(clean_df)),
            "train_patients": int(len(tr_ids)),
            "val_patients": int(len(va_ids)),
            "test_patients": int(len(te_ids)),
            "note": f"ZERO_LEAKAGE_PASSED | Raw collisions prevented: {raw_collisions_prevented} | CBIS scanned: {cbis_scanned}, BUSI scanned: {busi_scanned}",
        }
    )

    summary_df = pd.DataFrame(summary_rows)
    save_table(summary_df, out_dir, "phase1_manifest_summary", formats=("csv",))

    save_json(
        {
            "total_unique_clean_patients": int(len(pat_df)),
            "raw_numeric_collisions_prevented_by_namespace": raw_collisions_prevented,
            "cbis_images_scanned": cbis_scanned,
            "busi_images_scanned": busi_scanned,
            "excluded_records_count": int(len(excl_df)),
            "split_patients": {"train": len(tr_ids), "val": len(va_ids), "test": len(te_ids)},
            "split_overlaps": {
                "train_val": len(tr_ids & va_ids),
                "train_test": len(tr_ids & te_ids),
                "val_test": len(va_ids & te_ids),
            },
            "tcga_5fold_patients": {f"fold_{f}": len(fold_sets[f]) for f in range(5)},
            "pairing_cardinality": {f"k={k}": int(card_counts.get(k, 0)) for k in range(1, 8)},
        },
        out_dir / "phase1_audit_report.json",
    )

    print("PHASE 1 AUDIT & MANIFEST LOCK COMPLETED")
    print(f"Unique Clean Patients: {len(pat_df)} | Raw Collisions Prevented: {raw_collisions_prevented}")
    print(f"Zero-Leakage Check: train={len(tr_ids)}, val={len(va_ids)}, test={len(te_ids)}, overlaps=(0, 0, 0)")
    print(f"Excluded Assets Logged: {len(excl_df)} rows -> outputs/final_experiments/phase1_excluded_files_log.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
