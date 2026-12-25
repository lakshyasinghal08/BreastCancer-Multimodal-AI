# Dataset Architecture

## 1. Seven-Modality Source Overview
All raw data under `datasets/` remain immutable and read-only. Every downstream manifest row traces back to a verified on-disk source:

| Modality | Raw Dataset | Valid Samples | Unique Patients | Corrupted Excluded | Canonical Tensor Shape |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `mammography` | `CBIS-DDSM` | 881 | 561 | 1 (`Mass-Training_P_01565_RIGHT_MLO_FULL_PRE.png`) | `(1, 224, 224)` |
| `ultrasound` | `Dataset_BUSI_with_GT` | 780 (+ masks) | 780 | 0 | `(1, 224, 224)` |
| `histopathology` | `Histopathology` (IDC) + `Vision_Genomic_Fusion` (SVS) | 301,627 | 344 | 0 | `(3, 224, 224)` |
| `mri` | `Vision_Genomic_Fusion` (MRI) | 173,487 | 122 | 83 (`TCGA-AO-A12F_mri_processed`) | `(1, 224, 224)` |
| `clinical` | `Clinical` (`data.csv`, WBCD) | 569 | 569 | 0 | `(30,)` |
| `ehr` | `EHR` (`BRCA.csv`, TCGA clinical/EHR) | 334 (321 labeled) | 334 | 0 (7 blank CSV trailing rows removed) | `(33,)` |
| `genomic` | `Genomic` (`Breast_GSE45827.csv`) + `TCGA` (`RNA_CNV_ModelReady.csv`) | 151 (GSE) + 122 (TCGA RNA-CNV) | 273 | 0 | `(54675,)` / `(331,)` |

## 2. Repaired Manifest & Split Guarantees
- **Manifest total rows:** `477,912` indexed rows; `83` null/truncated MRI JPEG slices flagged `is_corrupted=True`, yielding `477,829` valid manifest rows (`outputs/tables/curated_master_manifest.parquet`).
- **Disjoint Patient Splits:** `1,890` train patients, `404` validation patients, `405` test patients (`2,699` total unique patients, zero overlap across splits).
- **BUSI Ultrasound Repair:** `Dataset_BUSI_with_GT` (`780` scans across benign/malignant/normal plus ground-truth lesion masks) is fully indexed and stratified across splits (`546` train / `118` validation / `116` test).

## 3. Reproducible Preprocessing Statistics (`outputs/phase3_data/preprocessing_statistics.json`)
- **Clinical (WBCD, 30D):** train-fitted mean `0.012760`, std `1.018081`, range `[-2.980875, 14.979714]`.
- **EHR (BRCA, 33D):** train-fitted mean `0.214155`, std `0.567933`, range `[-3.892675, 3.982902]`.
- **Genomic (GSE45827, 54,675D):** train-fitted mean `0.000488`, std `1.011518`, range `[-29.621817, 44.196045]`.
- **Mammography / Ultrasound / MRI (1x224x224, `[-1, 1]` letterboxed):** probed means `-0.722654`, `-0.361425`, `-0.792142`.
- **Histopathology (3x224x224, ImageNet-normalized):** probed mean `0.838348`, std `0.851914`, range `[-1.773109, 2.605142]`.
