"""Raw dataset inventory, integrity verification, patient mapping, and TCGA linkage audit."""

from __future__ import annotations

import csv
import json
import logging
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from PIL import Image

from src.utils.exceptions import DatasetError
from src.utils.paths import get_project_root

logger = logging.getLogger("BreastCancer-Multimodal-AI")

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_JPEG_MAGIC = b"\xff\xd8\xff"


def _verify_image_integrity(
    path: Path,
    full_decode: bool = True,
    file_size: Optional[int] = None,
    check_magic: bool = True,
) -> Tuple[bool, Optional[str]]:
    """Inspect file size, optional header magic bytes, and optional PIL.Image.verify()."""
    try:
        size = file_size if file_size is not None else path.stat().st_size
    except OSError as exc:
        return False, f"os_error: {exc}"
    if size == 0:
        return False, "zero_byte_file"

    if check_magic or full_decode:
        try:
            with open(path, "rb") as handle:
                hdr = handle.read(16)
        except OSError as exc:
            return False, f"unreadable_header: {exc}"

        ext = path.suffix.lower()
        if ext == ".png" and not hdr.startswith(_PNG_MAGIC):
            return False, "invalid_png_magic_bytes"
        if ext in (".jpg", ".jpeg") and not hdr.startswith(_JPEG_MAGIC):
            return False, "invalid_jpeg_magic_bytes"

    if full_decode:
        try:
            with Image.open(path) as img:
                img.verify()
        except Exception as exc:
            return False, f"pil_verify_failed: {exc}"
    return True, None


def _rel_posix(path: Path, root: Path) -> str:
    """Compute POSIX path relative to root without repeated expensive .resolve() syscalls."""
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.resolve().relative_to(root.resolve()).as_posix()


def audit_clinical_wbcd(datasets_root: Path, root: Path) -> Dict[str, Any]:
    """Audit raw datasets/Clinical/data.csv without modifying disk files."""
    csv_path = datasets_root / "Clinical" / "data.csv"
    if not csv_path.exists():
        raise DatasetError(f"Missing Clinical dataset: {csv_path}")

    df = pd.read_csv(csv_path)
    empty_cols = [str(c) for c in df.columns if df[c].isna().all()]
    clean_df = df.drop(columns=empty_cols) if empty_cols else df.copy()
    feature_cols = [c for c in clean_df.columns if c not in ("id", "diagnosis")]
    dup_rows = int(clean_df.duplicated().sum())
    dup_ids = int(clean_df["id"].duplicated().sum())
    missing_features = int(clean_df[feature_cols].isna().sum().sum())
    missing_labels = int(clean_df["diagnosis"].isna().sum())
    diag_counts = {str(k): int(v) for k, v in clean_df["diagnosis"].value_counts(dropna=False).items()}

    samples: List[Dict[str, Any]] = []
    patients: List[Dict[str, Any]] = []
    rel_csv = _rel_posix(csv_path, root)
    for idx in range(len(clean_df)):
        raw_id = str(clean_df.iloc[idx]["id"]).strip()
        pid = f"CLIN_{raw_id}"
        diag = str(clean_df.iloc[idx]["diagnosis"]).strip()
        label = 1 if diag == "M" else 0
        diag_label = "Malignant" if label == 1 else "Benign"
        samples.append(
            {
                "sample_id": f"CLIN_SMP_{idx:04d}_{raw_id}",
                "patient_id": pid,
                "raw_patient_id": raw_id,
                "dataset_name": "Clinical",
                "cohort": "WBCD_FNA",
                "modality": "clinical",
                "detected_modality": "Clinical",
                "file_path": rel_csv,
                "mask_path": None,
                "metadata_path": None,
                "diagnosis_label": diag_label,
                "subtype_label": diag,
                "label": label,
                "is_cell_line": False,
                "is_corrupted": False,
            }
        )
        patients.append(
            {
                "patient_id": pid,
                "raw_patient_id": raw_id,
                "namespace": "CLIN",
                "dataset_name": "Clinical",
                "id_representation": "Explicit FNA numeric case ID (namespaced to avoid collision with Histopathology IDs)",
                "sample_count": 1,
                "diagnosis_label": diag_label,
                "is_anonymous_proxy": False,
            }
        )

    registry = {
        "dataset_name": "Clinical",
        "modality": "Clinical",
        "source": "Wisconsin Breast Cancer Diagnostic (WBCD / Fine Needle Aspirate)",
        "patient_count": int(clean_df["id"].nunique()),
        "image_count": 0,
        "sample_count": len(clean_df),
        "feature_count": len(feature_cols),
        "class_distribution": diag_counts,
        "missing_values": int(df.isna().sum().sum()),
        "missing_values_after_dropping_empty_cols": missing_features + missing_labels,
        "dropped_empty_columns": empty_cols,
        "duplicate_samples": dup_rows,
        "duplicate_patient_ids": dup_ids,
        "corrupted_files": 0,
        "annotation_availability": "Binary FNA cytology diagnosis (diagnosis: B/M)",
    }
    return {"registry": registry, "samples": samples, "patients": patients, "corrupted_records": []}


def audit_ehr_brca(datasets_root: Path, root: Path) -> Dict[str, Any]:
    """Audit raw datasets/EHR/BRCA.csv, detecting blank rows and TCGA identifiers."""
    csv_path = datasets_root / "EHR" / "BRCA.csv"
    if not csv_path.exists():
        raise DatasetError(f"Missing EHR dataset: {csv_path}")

    raw_df = pd.read_csv(csv_path)
    all_nan_rows = int(raw_df.isna().all(axis=1).sum())
    dup_raw_rows = int(raw_df.duplicated().sum())
    df = raw_df.dropna(how="all").reset_index(drop=True)
    dup_valid_rows = int(df.duplicated().sum())
    dup_ids = int(df["Patient_ID"].duplicated().sum())
    missing_status = int(df["Patient_Status"].isna().sum())
    missing_visit_date = int(df["Date_of_Last_Visit"].isna().sum()) if "Date_of_Last_Visit" in df.columns else 0
    feature_cols = [c for c in df.columns if c not in ("Patient_ID", "Patient_Status")]
    status_counts = {str(k): int(v) for k, v in df["Patient_Status"].value_counts(dropna=False).items()}

    samples: List[Dict[str, Any]] = []
    patients: List[Dict[str, Any]] = []
    rel_csv = _rel_posix(csv_path, root)
    for idx in range(len(df)):
        raw_id = str(df.iloc[idx]["Patient_ID"]).strip()
        status_val = df.iloc[idx]["Patient_Status"]
        has_status = not pd.isna(status_val)
        status_str = str(status_val).strip() if has_status else "Missing"
        # Note: all TCGA-BRCA EHR rows are diagnosed breast carcinoma patients;
        # Patient_Status tracks Vital Status (Alive=0, Dead=1) while -1 denotes missing target.
        vital_label = 1 if status_str == "Dead" else (0 if status_str == "Alive" else -1)
        stage_str = str(df.iloc[idx].get("Tumour_Stage", "Unknown"))
        samples.append(
            {
                "sample_id": f"EHR_SMP_{idx:04d}_{raw_id}",
                "patient_id": raw_id,
                "raw_patient_id": raw_id,
                "dataset_name": "EHR",
                "cohort": "TCGA-BRCA-EHR",
                "modality": "ehr",
                "detected_modality": "EHR",
                "file_path": rel_csv,
                "mask_path": None,
                "metadata_path": None,
                "diagnosis_label": f"BRCA_{status_str}",
                "subtype_label": stage_str,
                "label": vital_label,
                "is_cell_line": False,
                "is_corrupted": False,
            }
        )
        patients.append(
            {
                "patient_id": raw_id,
                "raw_patient_id": raw_id,
                "namespace": "TCGA",
                "dataset_name": "EHR",
                "id_representation": "TCGA-XX-XXXX patient barcode (genuinely links with Vision_Genomic_Fusion subset)",
                "sample_count": 1,
                "diagnosis_label": f"BRCA_{status_str}",
                "is_anonymous_proxy": False,
            }
        )

    registry = {
        "dataset_name": "EHR",
        "modality": "EHR",
        "source": "TCGA-BRCA Clinical & RPPA Protein Expression Records (BRCA.csv)",
        "patient_count": int(df["Patient_ID"].nunique()),
        "image_count": 0,
        "raw_row_count": len(raw_df),
        "sample_count": len(df),
        "all_nan_empty_rows_removed": all_nan_rows,
        "feature_count": len(feature_cols),
        "class_distribution": status_counts,
        "missing_values": int(df.isna().sum().sum()),
        "missing_target_Patient_Status": missing_status,
        "missing_Date_of_Last_Visit": missing_visit_date,
        "duplicate_samples": dup_valid_rows,
        "duplicate_raw_empty_rows": dup_raw_rows,
        "duplicate_patient_ids": dup_ids,
        "corrupted_files": 0,
        "annotation_availability": "Tumour_Stage, Histology, ER/PR/HER2 status, Surgery_type, Patient_Status (Alive/Dead)",
    }
    return {"registry": registry, "samples": samples, "patients": patients, "corrupted_records": []}


def audit_genomic_gse45827(datasets_root: Path, root: Path) -> Dict[str, Any]:
    """Audit raw datasets/Genomic/Breast_GSE45827.csv quickly without 54k-column pandas overhead."""
    csv_path = datasets_root / "Genomic" / "Breast_GSE45827.csv"
    if not csv_path.exists():
        raise DatasetError(f"Missing Genomic dataset: {csv_path}")

    sample_ids: List[str] = []
    types: List[str] = []
    numeric_rows: List[np.ndarray] = []
    raw_row_hashes: set[tuple[str, ...]] = set()
    dup_rows = 0
    total_missing = 0

    with open(csv_path, "r", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        feature_cols = header[2:]
        for row in reader:
            row_key = tuple(row)
            if row_key in raw_row_hashes:
                dup_rows += 1
            else:
                raw_row_hashes.add(row_key)
            sample_ids.append(str(int(float(row[0]))))
            types.append(row[1].strip())
            vals = [float(x) if x not in ("", "NA", "nan", "NaN") else np.nan for x in row[2:]]
            arr = np.asarray(vals, dtype=np.float32)
            total_missing += int(np.isnan(arr).sum())
            numeric_rows.append(arr)

    mat = np.vstack(numeric_rows)
    zero_var_count = int((np.nanvar(mat, axis=0) == 0).sum())
    class_dist = dict(Counter(types))

    samples: List[Dict[str, Any]] = []
    patients: List[Dict[str, Any]] = []
    rel_csv = _rel_posix(csv_path, root)
    for idx, (raw_id, gtype) in enumerate(zip(sample_ids, types)):
        pid = f"GSE_{raw_id}"
        is_cell_line = gtype == "cell_line"
        label = 0 if gtype == "normal" else (1 if gtype in ("basal", "HER", "luminal_A", "luminal_B") else -1)
        samples.append(
            {
                "sample_id": f"GSE_SMP_{idx:04d}_{raw_id}",
                "patient_id": pid,
                "raw_patient_id": raw_id,
                "dataset_name": "Genomic",
                "cohort": "GSE45827",
                "modality": "genomic",
                "detected_modality": "Genomic",
                "file_path": rel_csv,
                "mask_path": None,
                "metadata_path": None,
                "diagnosis_label": "Normal" if gtype == "normal" else ("Cell_Line" if is_cell_line else f"Malignant_{gtype}"),
                "subtype_label": gtype,
                "label": label,
                "is_cell_line": is_cell_line,
                "is_corrupted": False,
            }
        )
        patients.append(
            {
                "patient_id": pid,
                "raw_patient_id": raw_id,
                "namespace": "GSE",
                "dataset_name": "Genomic",
                "id_representation": "GSE45827 microarray assay integer index (14 rows are cell_line controls, not human patients)",
                "sample_count": 1,
                "diagnosis_label": gtype,
                "is_anonymous_proxy": False,
            }
        )

    registry = {
        "dataset_name": "Genomic",
        "modality": "Genomic",
        "source": "GEO GSE45827 Breast Cancer Affymetrix U133 Plus 2.0 Microarray",
        "patient_count": len(set(sample_ids)),
        "image_count": 0,
        "sample_count": len(sample_ids),
        "feature_count": len(feature_cols),
        "zero_variance_features": zero_var_count,
        "class_distribution": class_dist,
        "missing_values": total_missing,
        "duplicate_samples": dup_rows,
        "corrupted_files": 0,
        "annotation_availability": "6 intrinsic subtypes/groups (basal, HER, luminal_A, luminal_B, cell_line, normal)",
    }
    return {"registry": registry, "samples": samples, "patients": patients, "corrupted_records": []}


def audit_ultrasound_busi(datasets_root: Path, root: Path) -> Dict[str, Any]:
    """Audit raw datasets/Dataset_BUSI_with_GT/ and pair base scans with GT masks."""
    busi_dir = datasets_root / "Dataset_BUSI_with_GT"
    if not busi_dir.exists():
        raise DatasetError(f"Missing Ultrasound dataset: {busi_dir}")

    class_counts: Counter[str] = Counter()
    mask_counts: Counter[str] = Counter()
    corrupted_records: List[Dict[str, Any]] = []
    missing_masks = 0
    total_images_on_disk = 0
    samples: List[Dict[str, Any]] = []
    patients: List[Dict[str, Any]] = []

    for cls_name in ("benign", "malignant", "normal"):
        cls_dir = busi_dir / cls_name
        if not cls_dir.exists():
            continue
        all_pngs = sorted(cls_dir.glob("*.png"))
        base_scans = [p for p in all_pngs if "_mask" not in p.name.lower()]
        mask_files = [p for p in all_pngs if "_mask" in p.name.lower()]
        total_images_on_disk += len(all_pngs)
        mask_counts[cls_name] = len(mask_files)

        # Verify masks too
        for m_path in mask_files:
            ok, reason = _verify_image_integrity(m_path, full_decode=True)
            if not ok:
                corrupted_records.append({"dataset_name": "Dataset_BUSI_with_GT", "file_path": _rel_posix(m_path, root), "reason": reason})

        for scan_path in base_scans:
            ok, reason = _verify_image_integrity(scan_path, full_decode=True)
            rel_scan = _rel_posix(scan_path, root)
            if not ok:
                corrupted_records.append({"dataset_name": "Dataset_BUSI_with_GT", "file_path": rel_scan, "reason": reason})
                continue

            primary_mask = cls_dir / f"{scan_path.stem}_mask.png"
            if not primary_mask.exists():
                missing_masks += 1
                rel_mask: Optional[str] = None
            else:
                rel_mask = _rel_posix(primary_mask, root)

            # Extract numeric index from e.g. 'benign (12)' -> 012
            m = re.search(r"\((\d+)\)", scan_path.stem)
            num_id = f"{int(m.group(1)):03d}" if m else scan_path.stem.replace(" ", "_")
            pid = f"BUSI_{cls_name}_{num_id}"
            label = 1 if cls_name == "malignant" else 0
            diag_label = "Malignant" if label == 1 else cls_name.title()
            class_counts[cls_name] += 1

            samples.append(
                {
                    "sample_id": f"BUSI_SMP_{cls_name}_{num_id}",
                    "patient_id": pid,
                    "raw_patient_id": scan_path.stem,
                    "dataset_name": "Dataset_BUSI_with_GT",
                    "cohort": "BUSI_Ultrasound",
                    "modality": "ultrasound",
                    "detected_modality": "Ultrasound",
                    "file_path": rel_scan,
                    "mask_path": rel_mask,
                    "metadata_path": None,
                    "diagnosis_label": diag_label,
                    "subtype_label": cls_name,
                    "label": label,
                    "is_cell_line": False,
                    "is_corrupted": False,
                }
            )
            patients.append(
                {
                    "patient_id": pid,
                    "raw_patient_id": scan_path.stem,
                    "namespace": "BUSI",
                    "dataset_name": "Dataset_BUSI_with_GT",
                    "id_representation": "Anonymous scan-level proxy ID (no source patient IDs exist; 1 scan = 1 proxy unit)",
                    "sample_count": 1,
                    "diagnosis_label": diag_label,
                    "is_anonymous_proxy": True,
                }
            )

    registry = {
        "dataset_name": "Dataset_BUSI_with_GT",
        "modality": "Ultrasound",
        "source": "Breast Ultrasound Images Dataset (Al-Dhabyani et al., BUSI)",
        "patient_count": len(patients),
        "patient_id_note": "Anonymous scan-level proxy IDs assigned (source filenames contain class+index only)",
        "image_count": len(samples),
        "mask_count": int(sum(mask_counts.values())),
        "total_png_files_on_disk": total_images_on_disk,
        "sample_count": len(samples),
        "feature_count": "2D Ultrasound Image + Binary GT Mask",
        "class_distribution": dict(class_counts),
        "missing_values": missing_masks,
        "missing_masks": missing_masks,
        "duplicate_samples": 0,
        "corrupted_files": len(corrupted_records),
        "annotation_availability": "Class folders (benign/malignant/normal) + 798 pixel GT tumor masks (18 multi-lesion scans have extra masks)",
    }
    return {"registry": registry, "samples": samples, "patients": patients, "corrupted_records": corrupted_records}


def audit_mammography_cbis(datasets_root: Path, root: Path) -> Dict[str, Any]:
    """Audit raw datasets/CBIS-DDSM/, matching PNGs to Supervisely JSON tags and excluding corrupted scans."""
    cbis_dir = datasets_root / "CBIS-DDSM"
    if not cbis_dir.exists():
        raise DatasetError(f"Missing Mammography dataset: {cbis_dir}")

    class_counts: Counter[str] = Counter()
    corrupted_records: List[Dict[str, Any]] = []
    orphan_json_count = 0
    raw_train_pids: set[str] = set()
    raw_test_pids: set[str] = set()
    samples: List[Dict[str, Any]] = []
    patient_diags: Dict[str, List[int]] = {}
    patient_raw_ids: Dict[str, str] = {}
    patient_sample_counts: Counter[str] = Counter()

    for folder_split in ("train", "test"):
        img_dir = cbis_dir / folder_split / "img"
        ann_dir = cbis_dir / folder_split / "ann"
        imgs = sorted(img_dir.glob("*.png")) if img_dir.exists() else []
        img_names = {p.name for p in imgs}
        anns = sorted(ann_dir.glob("*.json")) if ann_dir.exists() else []
        orphan_json_count += sum(1 for a in anns if a.name[:-5] not in img_names)

        for img_path in imgs:
            rel_img = _rel_posix(img_path, root)
            match = re.search(r"_(P_\d+)_", img_path.name)
            raw_pid = match.group(1) if match else img_path.stem
            pid = f"CBIS_{raw_pid}"
            if folder_split == "train":
                raw_train_pids.add(raw_pid)
            else:
                raw_test_pids.add(raw_pid)

            ann_path = ann_dir / f"{img_path.name}.json"
            rel_ann = _rel_posix(ann_path, root) if ann_path.exists() else None
            tags_lower: List[str] = []
            if ann_path.exists():
                payload = json.loads(ann_path.read_text(encoding="utf-8", errors="ignore"))
                tags_lower.extend(str(t.get("name", "")).lower() for t in payload.get("tags", []))
                for obj in payload.get("objects", []):
                    tags_lower.extend(str(t.get("name", "")).lower() for t in obj.get("tags", []))

            if any("malignant" in t for t in tags_lower):
                pathology = "MALIGNANT"
                label = 1
            elif any("benign_without_callback" in t for t in tags_lower):
                pathology = "BENIGN_WITHOUT_CALLBACK"
                label = 0
            elif any("benign" in t for t in tags_lower):
                pathology = "BENIGN"
                label = 0
            else:
                pathology = "UNKNOWN"
                label = -1

            ok, reason = _verify_image_integrity(img_path, full_decode=True)
            if not ok:
                corrupted_records.append(
                    {"dataset_name": "CBIS-DDSM", "file_path": rel_img, "patient_id": pid, "reason": reason}
                )
                continue

            class_counts[pathology] += 1
            patient_diags.setdefault(pid, []).append(label)
            patient_raw_ids[pid] = raw_pid
            patient_sample_counts[pid] += 1

            samples.append(
                {
                    "sample_id": f"CBIS_SMP_{folder_split}_{img_path.stem}",
                    "patient_id": pid,
                    "raw_patient_id": raw_pid,
                    "dataset_name": "CBIS-DDSM",
                    "cohort": "CBIS-DDSM",
                    "modality": "mammography",
                    "detected_modality": "Mammography",
                    "file_path": rel_img,
                    "mask_path": None,
                    "metadata_path": rel_ann,
                    "diagnosis_label": "Malignant" if label == 1 else "Benign",
                    "subtype_label": pathology,
                    "label": label,
                    "is_cell_line": False,
                    "is_corrupted": False,
                }
            )

    raw_overlap = raw_train_pids & raw_test_pids
    patients: List[Dict[str, Any]] = []
    for pid in sorted(patient_raw_ids.keys()):
        labels = patient_diags[pid]
        p_diag = "Malignant" if max(labels) == 1 else "Benign"
        patients.append(
            {
                "patient_id": pid,
                "raw_patient_id": patient_raw_ids[pid],
                "namespace": "CBIS",
                "dataset_name": "CBIS-DDSM",
                "id_representation": "Explicit CBIS-DDSM patient ID (P_XXXXX); raw train/test folders share 9 patients so splits must re-group by patient",
                "sample_count": int(patient_sample_counts[pid]),
                "diagnosis_label": p_diag,
                "is_anonymous_proxy": False,
            }
        )

    registry = {
        "dataset_name": "CBIS-DDSM",
        "modality": "Mammography",
        "source": "Curated Breast Imaging Subset of DDSM (CBIS-DDSM)",
        "patient_count": len(patients),
        "raw_total_pngs": len(samples) + len(corrupted_records),
        "image_count": len(samples),
        "sample_count": len(samples),
        "feature_count": "2D Full/ROI Mammogram + Supervisely JSON Bitmap/Tags",
        "class_distribution": dict(class_counts),
        "missing_values": 0,
        "orphan_json_annotations": orphan_json_count,
        "raw_folder_train_test_patient_overlap": len(raw_overlap),
        "duplicate_samples": 0,
        "corrupted_files": len(corrupted_records),
        "corrupted_excluded_paths": [c["file_path"] for c in corrupted_records],
        "annotation_availability": "Supervisely JSON per image (pathology, abnormality type, breast density, subtlety, bitmap ROI)",
    }
    return {"registry": registry, "samples": samples, "patients": patients, "corrupted_records": corrupted_records}


def audit_histopathology_idc(datasets_root: Path, root: Path, sample_verify_stride: int = 200) -> Dict[str, Any]:
    """Audit raw datasets/Histopathology/ patient directories (0=non-IDC, 1=IDC)."""
    histo_dir = datasets_root / "Histopathology"
    if not histo_dir.exists():
        raise DatasetError(f"Missing Histopathology dataset: {histo_dir}")

    samples: List[Dict[str, Any]] = []
    patients: List[Dict[str, Any]] = []
    corrupted_records: List[Dict[str, Any]] = []
    class_counts: Counter[str] = Counter()
    idx_counter = 0

    for pt_dir in sorted(d for d in histo_dir.iterdir() if d.is_dir()):
        raw_id = pt_dir.name.strip()
        pid = f"HISTO_{raw_id}"
        n0 = 0
        n1 = 0
        for cls_name, label, diag_label in (("0", 0, "Benign"), ("1", 1, "Malignant (IDC)")):
            sub_dir = pt_dir / cls_name
            if not sub_dir.exists():
                continue
            with os.scandir(sub_dir) as it:
                for entry in it:
                    if not entry.is_file() or not entry.name.lower().endswith(".png"):
                        continue
                    fp = Path(entry.path)
                    full_dec = (idx_counter % sample_verify_stride) == 0
                    idx_counter += 1
                    fsize = entry.stat().st_size
                    ok, reason = _verify_image_integrity(
                        fp, full_decode=full_dec, file_size=fsize, check_magic=full_dec
                    )
                    if not ok:
                        corrupted_records.append(
                            {"dataset_name": "Histopathology", "file_path": _rel_posix(fp, root), "reason": reason}
                        )
                        continue
                    if label == 0:
                        n0 += 1
                        class_counts["non_IDC_0"] += 1
                    else:
                        n1 += 1
                        class_counts["IDC_1"] += 1
                    samples.append(
                        {
                            "sample_id": f"HISTO_SMP_{raw_id}_{cls_name}_{idx_counter}",
                            "patient_id": pid,
                            "raw_patient_id": raw_id,
                            "dataset_name": "Histopathology",
                            "cohort": "IDC_Histopathology",
                            "modality": "histopathology",
                            "detected_modality": "Histopathology",
                            "file_path": _rel_posix(fp, root),
                            "mask_path": None,
                            "metadata_path": None,
                            "diagnosis_label": diag_label,
                            "subtype_label": f"idc_{cls_name}",
                            "label": label,
                            "is_cell_line": False,
                            "is_corrupted": False,
                        }
                    )
        idc_ratio = n1 / max(1, n0 + n1)
        patients.append(
            {
                "patient_id": pid,
                "raw_patient_id": raw_id,
                "namespace": "HISTO",
                "dataset_name": "Histopathology",
                "id_representation": "Explicit slide patient ID (namespaced HISTO_ to prevent collision with WBCD id=8913)",
                "sample_count": n0 + n1,
                "diagnosis_label": f"IDC_ratio_{idc_ratio:.2f}",
                "is_anonymous_proxy": False,
            }
        )

    registry = {
        "dataset_name": "Histopathology",
        "modality": "Histopathology",
        "source": "Breast Histopathology Images (IDC Regular 50x50 WSI Patches, Janowczyk & Madabhushi)",
        "patient_count": len(patients),
        "image_count": len(samples),
        "sample_count": len(samples),
        "feature_count": "2D 50x50 RGB H&E Patch (minor edge tiles vary down to 5x43)",
        "class_distribution": dict(class_counts),
        "missing_values": 0,
        "duplicate_samples": 0,
        "corrupted_files": len(corrupted_records),
        "verification_note": f"100% file size check + 1-in-{sample_verify_stride} PNG magic-byte & PIL decode check",
        "annotation_availability": "Binary patch folder labels (0=non-IDC, 1=IDC)",
    }
    return {"registry": registry, "samples": samples, "patients": patients, "corrupted_records": corrupted_records}


def audit_vision_genomic_fusion(
    datasets_root: Path,
    root: Path,
    ehr_patient_ids: set[str],
    sample_verify_stride: int = 250,
) -> Dict[str, Any]:
    """Audit raw datasets/Vision_Genomic_Fusion/ including MRI, SVS, RNA, CNV, Mutations, Clinical."""
    vgf_dir = datasets_root / "Vision_Genomic_Fusion"
    patch_root = vgf_dir / "MRI_and_SVS_Patches" / "MRI_and_SVS_Patches"
    if not patch_root.exists():
        raise DatasetError(f"Missing Vision_Genomic_Fusion patches directory: {patch_root}")

    demo_df = pd.read_csv(vgf_dir / "Clinical_Demographic_Data.csv", low_memory=False)
    rna_mr = pd.read_csv(vgf_dir / "RNA_CNV_ModelReady.csv", usecols=["Patient_ID"])
    mut_df = pd.read_csv(vgf_dir / "Mutations_Dataset.csv", usecols=["Patient_ID"])
    rna_raw_ids = pd.read_csv(vgf_dir / "RNA_RAW.csv", usecols=["Patient_ID"]).iloc[:, 0].astype(str).str.strip()
    cnv_nulls = 0
    cnv_pid_seen: set[str] = set()
    cnv_dup_pids = 0
    with open(vgf_dir / "CNV_RAW.csv", "r", encoding="utf-8") as handle:
        cnv_reader = csv.reader(handle)
        _ = next(cnv_reader)
        for row in cnv_reader:
            if not row:
                continue
            pid_c = row[0].strip()
            if pid_c in cnv_pid_seen:
                cnv_dup_pids += 1
            else:
                cnv_pid_seen.add(pid_c)
            cnv_nulls += sum(1 for cell in row if cell in ("", "NA", "nan", "NaN"))
    treat_ids = set(
        pd.read_csv(vgf_dir / "Clinical_Treatment_Data.csv", usecols=[0]).iloc[:, 0].dropna().astype(str).str.strip()
    )

    demo_by_pid = {
        str(demo_df.iloc[i]["Patient_ID"]).strip(): demo_df.iloc[i]
        for i in range(len(demo_df))
    }
    rna_mr_pids = set(rna_mr["Patient_ID"].astype(str).str.strip())
    mut_pids = set(mut_df["Patient_ID"].astype(str).str.strip())

    samples: List[Dict[str, Any]] = []
    patients: List[Dict[str, Any]] = []
    linkage_rows: List[Dict[str, Any]] = []
    corrupted_records: List[Dict[str, Any]] = []
    mod_counts: Counter[str] = Counter()
    idx_counter = 0

    for pt_dir in sorted(d for d in patch_root.iterdir() if d.is_dir()):
        pid = pt_dir.name.strip()
        demo_row = demo_by_pid.get(pid)
        stage = str(demo_row["diagnoses_ajcc_pathologic_stage"]) if demo_row is not None and not pd.isna(demo_row["diagnoses_ajcc_pathologic_stage"]) else "Unknown"
        vital = str(demo_row["demographic_vital_status"]) if demo_row is not None and not pd.isna(demo_row["demographic_vital_status"]) else "Unknown"

        mri_cnt = 0
        svs_cnt = 0
        for sub_dir in sorted(d for d in pt_dir.iterdir() if d.is_dir()):
            low = sub_dir.name.lower()
            is_mri = "mri" in low
            is_svs = "svs" in low
            if not (is_mri or is_svs):
                continue
            modality = "mri" if is_mri else "histopathology"
            detected = "MRI" if is_mri else "Histopathology"
            stack = [sub_dir]
            while stack:
                cur = stack.pop()
                with os.scandir(cur) as it:
                    for entry in sorted(it, key=lambda e: e.name):
                        if entry.is_dir():
                            stack.append(Path(entry.path))
                            continue
                        if not entry.is_file() or not entry.name.lower().endswith((".jpg", ".jpeg", ".png")):
                            continue
                        fp = Path(entry.path)
                        full_dec = (idx_counter % sample_verify_stride) == 0
                        idx_counter += 1
                        fsize = entry.stat().st_size
                        ok, reason = _verify_image_integrity(
                            fp, full_decode=full_dec, file_size=fsize, check_magic=full_dec
                        )
                        if not ok:
                            corrupted_records.append(
                                {"dataset_name": "Vision_Genomic_Fusion", "file_path": _rel_posix(fp, root), "reason": reason}
                            )
                            continue
                        if is_mri:
                            mri_cnt += 1
                            mod_counts["MRI"] += 1
                        else:
                            svs_cnt += 1
                            mod_counts["Histopathology_SVS"] += 1
                        samples.append(
                            {
                                "sample_id": f"VGF_SMP_{pid}_{modality.upper()}_{idx_counter}",
                                "patient_id": pid,
                                "raw_patient_id": pid,
                                "dataset_name": "Vision_Genomic_Fusion",
                                "cohort": "TCGA-BRCA-VGF",
                                "modality": modality,
                                "detected_modality": detected,
                                "file_path": _rel_posix(fp, root),
                                "mask_path": None,
                                "metadata_path": "datasets/Vision_Genomic_Fusion/Clinical_Demographic_Data.csv",
                                "diagnosis_label": "Malignant (Invasive Carcinoma)",
                                "subtype_label": stage,
                                "label": 1,
                                "is_cell_line": False,
                                "is_corrupted": False,
                            }
                        )

        has_ehr = pid in ehr_patient_ids
        has_mut = pid in mut_pids
        has_rna_cnv = pid in rna_mr_pids
        has_treat = pid in treat_ids
        linked_count = int(mri_cnt > 0) + int(svs_cnt > 0) + int(has_rna_cnv) + 1 + int(has_ehr)
        linkage_rows.append(
            {
                "patient_id": pid,
                "mri_slices": mri_cnt,
                "svs_patches": svs_cnt,
                "has_mri": int(mri_cnt > 0),
                "has_svs": int(svs_cnt > 0),
                "has_rna_cnv_modelready": int(has_rna_cnv),
                "has_mutations": int(has_mut),
                "has_tcga_clinical_demo": int(demo_row is not None),
                "has_tcga_treatment": int(has_treat),
                "has_ehr_brca": int(has_ehr),
                "linked_modalities_count": linked_count,
                "ajcc_pathologic_stage": stage,
                "vital_status": vital,
            }
        )
        patients.append(
            {
                "patient_id": pid,
                "raw_patient_id": pid,
                "namespace": "TCGA",
                "dataset_name": "Vision_Genomic_Fusion",
                "id_representation": "TCGA-XX-XXXX patient barcode (genuinely linked across MRI, optional SVS, RNA/CNV, TCGA Clinical, and 47-patient EHR overlap)",
                "sample_count": mri_cnt + svs_cnt,
                "diagnosis_label": "Malignant (Invasive Carcinoma)",
                "is_anonymous_proxy": False,
            }
        )

    registry = {
        "dataset_name": "Vision_Genomic_Fusion",
        "modality": "Multimodal (MRI + SVS Histopathology + RNA/CNV + TCGA Clinical)",
        "source": "TCGA-BRCA Multimodal Imaging & Omics Cohort",
        "patient_count": len(patients),
        "mri_patient_count": sum(1 for r in linkage_rows if r["has_mri"] == 1),
        "svs_patient_count": sum(1 for r in linkage_rows if r["has_svs"] == 1),
        "ehr_overlap_patient_count": sum(1 for r in linkage_rows if r["has_ehr_brca"] == 1),
        "five_way_linked_patient_count": sum(1 for r in linkage_rows if r["linked_modalities_count"] == 5),
        "image_count": len(samples),
        "mri_slice_count": int(mod_counts["MRI"]),
        "svs_patch_count": int(mod_counts["Histopathology_SVS"]),
        "sample_count": len(samples),
        "feature_count": "2D MRI/SVS + 331 ModelReady RNA/CNV + 84 Demo cols + 242 Treatment cols",
        "class_distribution": {"Malignant (Invasive Carcinoma)": len(patients)},
        "missing_values": int(demo_df.isna().sum().sum()) + cnv_nulls,
        "duplicate_aliquot_rows_in_RNA_RAW": int(rna_raw_ids.duplicated().sum()),
        "duplicate_aliquot_rows_in_CNV_RAW": cnv_dup_pids,
        "patients_missing_svs_patches": sum(1 for r in linkage_rows if r["has_svs"] == 0),
        "patients_missing_mutations": sum(1 for r in linkage_rows if r["has_mutations"] == 0),
        "duplicate_samples": 0,
        "corrupted_files": len(corrupted_records),
        "verification_note": f"100% file size check + 1-in-{sample_verify_stride} JPEG magic-byte & PIL decode check",
        "annotation_availability": "TCGA AJCC Stage, T/N/M, vital status, treatment outcomes, RNA/CNV/Mutations",
    }
    return {
        "registry": registry,
        "samples": samples,
        "patients": patients,
        "linkage_rows": linkage_rows,
        "corrupted_records": corrupted_records,
    }


def run_raw_dataset_audit(base_dir: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Run read-only empirical audit across all 7 real datasets under datasets/."""
    root = Path(base_dir).resolve() if base_dir is not None else get_project_root()
    datasets_root = root / "datasets"
    if not datasets_root.exists():
        raise DatasetError(f"Datasets root not found: {datasets_root}")

    logger.info("Auditing all 7 raw datasets under %s...", datasets_root)
    res_clin = audit_clinical_wbcd(datasets_root, root)
    res_ehr = audit_ehr_brca(datasets_root, root)
    res_gen = audit_genomic_gse45827(datasets_root, root)
    res_busi = audit_ultrasound_busi(datasets_root, root)
    res_cbis = audit_mammography_cbis(datasets_root, root)
    res_histo = audit_histopathology_idc(datasets_root, root)

    ehr_pids = {str(p["patient_id"]) for p in res_ehr["patients"]}
    res_vgf = audit_vision_genomic_fusion(datasets_root, root, ehr_patient_ids=ehr_pids)

    all_registries = [
        res_cbis["registry"],
        res_busi["registry"],
        res_histo["registry"],
        res_clin["registry"],
        res_ehr["registry"],
        res_gen["registry"],
        res_vgf["registry"],
    ]
    all_samples = (
        res_cbis["samples"]
        + res_busi["samples"]
        + res_histo["samples"]
        + res_clin["samples"]
        + res_ehr["samples"]
        + res_gen["samples"]
        + res_vgf["samples"]
    )
    all_patients = (
        res_cbis["patients"]
        + res_busi["patients"]
        + res_histo["patients"]
        + res_clin["patients"]
        + res_ehr["patients"]
        + res_gen["patients"]
        + res_vgf["patients"]
    )
    all_corrupted = (
        res_cbis["corrupted_records"]
        + res_busi["corrupted_records"]
        + res_histo["corrupted_records"]
        + res_vgf["corrupted_records"]
    )

    df_registry = pd.DataFrame(all_registries)
    df_samples = pd.DataFrame(all_samples)
    df_patients = pd.DataFrame(all_patients)
    df_linkage = pd.DataFrame(res_vgf["linkage_rows"])

    logger.info(
        "Raw audit complete: %d valid curated samples, %d dataset-scoped patient rows, %d corrupted files excluded.",
        len(df_samples),
        len(df_patients),
        len(all_corrupted),
    )
    return {
        "registry_df": df_registry,
        "samples_df": df_samples,
        "patients_df": df_patients,
        "tcga_linkage_df": df_linkage,
        "corrupted_records": all_corrupted,
    }
