# Phase 2 Validation, Split Reconstruction & Cohort Engineering Report

Generated: 2026-12-11T22:09:03.847070
Random Seed: `42` | Split Ratios: `70% Train / 15% Validation / 15% Test` | K-Folds: `5`

## 1. Verified Dataset Inventory
| dataset_name          | modality                                                        |   patient_count |   image_count |   sample_count | feature_count                                                           |   missing_values |   corrupted_files |
|:----------------------|:----------------------------------------------------------------|----------------:|--------------:|---------------:|:------------------------------------------------------------------------|-----------------:|------------------:|
| CBIS-DDSM             | Mammography                                                     |             561 |           881 |            881 | 2D Full/ROI Mammogram + Supervisely JSON Bitmap/Tags                    |                0 |                 1 |
| Dataset_BUSI_with_GT  | Ultrasound                                                      |             780 |           780 |            780 | 2D Ultrasound Image + Binary GT Mask                                    |                0 |                 0 |
| Histopathology        | Histopathology                                                  |             229 |        224872 |         224872 | 2D 50x50 RGB H&E Patch (minor edge tiles vary down to 5x43)             |                0 |                 0 |
| Clinical              | Clinical                                                        |             569 |             0 |            569 | 30                                                                      |              569 |                 0 |
| EHR                   | EHR                                                             |             334 |             0 |            334 | 14                                                                      |               30 |                 0 |
| Genomic               | Genomic                                                         |             151 |             0 |            151 | 54675                                                                   |                0 |                 0 |
| Vision_Genomic_Fusion | Multimodal (MRI + SVS Histopathology + RNA/CNV + TCGA Clinical) |             122 |        250325 |         250325 | 2D MRI/SVS + 331 ModelReady RNA/CNV + 84 Demo cols + 242 Treatment cols |             6786 |                 0 |

## 2. Critical Data Integrity Findings (Empirical Inspection of `datasets/`)
- **Corrupted Mammogram Excluded**: `1` file(s) failed `PIL.Image.verify()` (`Mass-Training_P_01565_RIGHT_MLO_FULL_PRE.png`, Truncated File Read) and were excluded cleanly from usable manifests while preserving `datasets/` untouched.
- **CBIS-DDSM Orphan JSONs & Raw Split Leakage**: Raw CBIS-DDSM folders contain 2,221 orphan JSONs in `train/ann/` without matching images in `train/img/` and 9 overlapping `P_XXXXX` patients between raw `train/` and `test/`. Reconstructed splits group strictly by `CBIS_P_XXXXX` (`0` overlap).
- **Dataset_BUSI_with_GT (Ultrasound) Repair**: Previously dropped 100% (780/780 scans) because `patient_id` was `NaN` in `master_manifest.parquet`. Repaired via deterministic scan-level anonymous IDs (`BUSI_<class>_<index>`), pairing all 780 valid scans with GT masks (`798` total masks, 0 corrupted).
- **Clinical vs Histopathology Collision Fixed**: Raw patient ID `8913` existed in both WBCD Clinical and IDC Histopathology (`Clinical, Histopathology: 1` false link in legacy registry). Fixed via mandatory namespacing (`CLIN_8913` vs `HISTO_8913`).
- **EHR (`BRCA.csv`) Empty Rows & Missing Targets**: Detected and removed 7 trailing 100%-NaN rows (`6` exact duplicates). Among 334 valid TCGA patients, 13 lack `Patient_Status` and 17 lack `Date_of_Last_Visit`.
- **Genomic (`Breast_GSE45827.csv`) Cell Lines**: 151 samples include `14` immortalized `cell_line` controls alongside `7` normal and `130` malignant subtypes.

## 3. Multimodal Cohort Linkage Feasibility
- **End-to-End 7-Modality Patient-Level Linkage**: **0 patients** exist across all 7 modalities (`CBIS-DDSM`, `BUSI`, `Histopathology-IDC`, `Clinical-WBCD`, `Genomic-GSE45827` are disjoint cohorts).
- **Genuine Intra-TCGA Linked Cohort (`Vision_Genomic_Fusion` + `EHR`)**:
  - `122` TCGA-BRCA patients have linked **MRI slices (173,570) + RNA/CNV (`RNA_CNV_ModelReady`, 331 features) + Clinical Demographic & Treatment records**.
  - `115` of those `122` patients also have **SVS Histopathology patches (76,755)**.
  - `47` of those `122` patients genuinely overlap **`EHR/BRCA.csv` (RPPA proteomics)** (`41` have all 5: MRI + SVS + RNA/CNV + TCGA Clinical + EHR).
  - *Crucial Limitation*: All `122` TCGA-VGF patients are Malignant invasive carcinoma (`0` Benign/Normal controls).
- **Scientifically Valid Fusion Strategy**:
  1. Train independent unimodal experts on patient-disjoint splits of each modality (`Track A`).
  2. Never fabricate cross-dataset patients (`CBIS + BUSI + Clinical`).
  3. Restrict end-to-end multimodal representation fusion to genuinely paired TCGA-BRCA patients (`Track B`: `tcga_paired_multimodal_splits.parquet`) for within-TCGA tasks (stage/receptor/survival) or calibrated mask-aware late fusion without dataset-shortcut confounding.

## 4. Reconstructed Patient-Level Split Summary (Zero Leakage Verified)
| dataset_name          | modality       |   total_patients |   total_samples |   train_patients |   train_samples |   train_pos_label_1 |   train_neg_label_0 |   validation_patients |   validation_samples |   validation_pos_label_1 |   validation_neg_label_0 |   test_patients |   test_samples |   test_pos_label_1 |   test_neg_label_0 |
|:----------------------|:---------------|-----------------:|----------------:|-----------------:|----------------:|--------------------:|--------------------:|----------------------:|---------------------:|-------------------------:|-------------------------:|----------------:|---------------:|-------------------:|-------------------:|
| CBIS-DDSM             | Mammography    |              561 |             881 |              392 |             613 |                 251 |                 362 |                    84 |                  133 |                       52 |                       81 |              85 |            135 |                 59 |                 76 |
| Clinical              | Clinical       |              569 |             569 |              398 |             398 |                 148 |                 250 |                    86 |                   86 |                       32 |                       54 |              85 |             85 |                 32 |                 53 |
| Dataset_BUSI_with_GT  | Ultrasound     |              780 |             780 |              546 |             546 |                 147 |                 399 |                   118 |                  118 |                       32 |                       86 |             116 |            116 |                 31 |                 85 |
| EHR                   | EHR            |              334 |             334 |              234 |             234 |                  48 |                 177 |                    50 |                   50 |                        9 |                       39 |              50 |             50 |                  9 |                 39 |
| Genomic               | Genomic        |              151 |             151 |              106 |             106 |                  91 |                   5 |                    21 |                   21 |                       18 |                        1 |              24 |             24 |                 21 |                  1 |
| Histopathology        | Histopathology |              229 |          224872 |              161 |          155100 |               44999 |              110101 |                    34 |                35090 |                    11172 |                    23918 |              34 |          34682 |               9573 |              25109 |
| Vision_Genomic_Fusion | Histopathology |              115 |           76755 |               81 |           53741 |               53741 |                   0 |                    16 |                11061 |                    11061 |                        0 |              18 |          11953 |              11953 |                  0 |
| Vision_Genomic_Fusion | MRI            |              122 |          173570 |               86 |          129563 |              129563 |                   0 |                    18 |                21679 |                    21679 |                        0 |              18 |          22328 |              22328 |                  0 |
