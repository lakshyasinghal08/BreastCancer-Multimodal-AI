# Previous Phase Validation Report (Phase 1 & Phase 2 Pre-Check)

Validated on: `2026-12-11`

## 1. Repository & Code Quality Verification
- **AST Lint & Hygiene Scan**: Scanned all `86` Python files across `src/`, `scripts/`, and `tests/`. Observed **0 unused imports (`F401`)** and **0 unused local variables (`F841`)**.
- **Module Import & Path Integrity**: Verified `python scripts/validate_repository.py` imported all `22` `src.*` packages without error and discovered `52` historical artifacts in `outputs/models/` (which must remain untouched in Phase 3).
- **Split Integrity & Patient Leakage**: Verified zero patient overlap across `outputs/splits/train.parquet` (`1,890` patients, `340,301` samples), `validation.parquet` (`404` patients, `68,238` samples), and `test.parquet` (`405` patients, `69,373` samples), with `Dataset_BUSI_with_GT` Ultrasound properly present in all splits and `Mass-Training_P_01565_RIGHT_MLO_FULL_PRE.png` excluded.

## 2. Issues Identified & Resolved Before Phase 3
1. **EHR Feature Dimension Mismatch (`configs/models.yaml` & `configs/data.yaml`)**:
   - *Problem*: `configs/models.yaml` listed `experts.ehr.in_features: 16`, whereas the verified Phase 2 `TabularFeatureEncoder` (`ehr_brca` in `outputs/reports/phase2_preprocessing_metadata.json`) emits **33 features** (`5` numeric + `5` missingness indicators + `23` one-hot categorical tokens).
   - *Fix*: Updated `experts.ehr.in_features: 33` in `configs/models.yaml` and added `ehr_encoded: 33` in `configs/data.yaml`.
2. **Vision Experts Missing Standalone Classification Heads (`configs/models.yaml`)**:
   - *Problem*: `LightweightVisionEncoder` projects images to `128-D` latent embeddings only, with no standalone classification logits layer required for independent Phase 3 training.
   - *Fix*: Updated `configs/models.yaml` vision expert specs to `LightweightVisionClassifier` (`classifier_hidden_dim: 64`, `dropout: 0.15`), pairing `LightweightVisionEncoder` with a unified classification head while preserving the underlying `LightweightVisionEncoder` classes for backward compatibility.
3. **Histopathology Cross-Cohort Contamination Risk & Genomic `-1` Target Guard (`src/datasets/modality_loaders.py`)**:
   - *Problem*: Both `Histopathology` (IDC `50x50` patches with labels `0`/`1`) and `Vision_Genomic_Fusion` (TCGA SVS patches, all `label=1`) share `modality="histopathology"`. Additionally, `Genomic` (`GSE45827`) includes `14` `cell_line` rows with `label=-1`, and `Vision_Genomic_Fusion` MRI rows have constant `label=1` (100% malignant).
   - *Fix*: Added `dataset_name` filtering (so the Histopathology expert trains strictly on the `Histopathology` IDC cohort), deterministic `patient_sample_cap` support for balanced patient-level CPU training, `exclude_cell_lines=True` + `subtype_target` tensor support for Genomics, and real clinical tumor-stage labeling (`mri_target_task="pathologic_t_ge_2"`, `T2+` vs `T1` from `Clinical_Demographic_Data.csv`, 0 missing across 122 TCGA patients) for MRI.
4. **Trainer Return Typing (`src/training/trainer.py`)**:
   - *Problem*: `train_epoch` and `validate_epoch` were annotated `Dict[str, float]` despite `compute_classification_metrics` returning `Dict[str, Any]` (including integer confusion counts `tp`, `tn`, `fp`, `fn`).
   - *Fix*: Updated return annotations to `Dict[str, Any]`.

## 3. Post-Fix Verification Results
- `python scripts/validate_repository.py`: **`REPOSITORY VALIDATION PASSED`** (`22` `src` packages, `0` leakage).
- `python -m unittest discover -s tests -v`: **Ran 28 tests in 5.852s — `OK`** (100% pass across Phase 1 & Phase 2 QA suites including all 7 real modality DataLoaders).
