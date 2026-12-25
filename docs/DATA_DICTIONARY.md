# Data Dictionary

## 1. `outputs/tables/curated_master_manifest.parquet` (`477,912` rows, `27` columns)
| Column | Type | Description |
| :--- | :--- | :--- |
| `sample_id` | `string` | Unique sample identifier across all datasets |
| `patient_id` | `string` | Namespaced patient identifier (`CLIN_*`, `CBIS_P_*`, `BUSI_*`, `HISTO_*`, `GSE_*`, `TCGA-*`) |
| `raw_patient_id` | `string` | Original un-namespaced cohort ID |
| `dataset_name` | `string` | Source folder name under `datasets/` |
| `cohort` | `string` | Cohort grouping identifier |
| `modality` / `detected_modality` | `string` | Normalized modality (`mammography`, `ultrasound`, `histopathology`, `mri`, `clinical`, `ehr`, `genomic`) |
| `file_path` | `string` | Relative path from repository root to data file |
| `mask_path` | `string` | Relative path to binary lesion segmentation mask (BUSI only) |
| `metadata_path` | `string` | Relative path to auxiliary clinical/JSON metadata |
| `diagnosis_label` / `diagnosis` | `string` | Canonical diagnosis string |
| `subtype_label` | `string` | Cohort-specific subtype or class label |
| `label` | `int64` | Binary target (`0` benign/normal/alive, `1` malignant/deceased, `-1` unknown) |
| `is_cell_line` | `bool` | Flags GSE45827 cell-line records (`14` samples) |
| `is_corrupted` | `bool` | Flags corrupted/unreadable files (`83` null MRI slices excluded from valid splits) |
| `split` / `fold` | `string` / `int64` | Patient-level deterministic split (`train`/`validation`/`test`) and 5-fold index |
| `availability_mask` | `string` | 7-bit patient modality vector e.g. `[0 0 1 1 0 1 1]` |
| `<modality>_available` | `bool` (x7) | Individual availability flags for each canonical modality |
| `modality_count` | `int64` | Count of distinct available modalities for the patient (`1..4`) |

## 2. `outputs/tables/universal_patient_mapping.parquet` (`2,699` rows)
One row per unique verified patient containing `patient_id`, `datasets`, `diagnosis_label`, `diagnosis_name`, `split`, `fold`, `availability_mask`, all 7 `<modality>_available` booleans, `modality_count`, `combination_label`, and `sample_count`.
