# Reproducibility Contract & Technical Debt

## Reproducibility Rules Implemented
1. **Dynamic Root Resolution:** All relative paths resolve against `src.utils.paths.get_project_root()` or the `BCA_BASE_DIR` environment variable. Zero `D:\` or `C:\` paths remain in `src/`, `configs/`, `scripts/`, or `tests/`.
2. **YAML Single Source of Truth:** Parameters live in `configs/{default,data,models,training,evaluation}.yaml`.
3. **Zero-Leakage Splitting:** `src.data.splits.verify_zero_patient_leakage` enforces strictly disjoint train/validation/test patient IDs.
4. **Archived Legacy Artifacts:** Non-modular `scratch/` scripts, redundant root mirrors (`figures/`, `tables/`, `reports/`, `models/`), and mock deployment scripts are preserved under `archive/` without modifying `datasets/` or genuine checkpoints.

## Remaining Technical Debt Requiring Phase 2 Experimental Recovery
- Missing `Dataset_BUSI_with_GT` (780 ultrasound samples) from historical `outputs/splits/*.parquet`.
- Disjoint single-modality cohorts (`93.6%` of split patients have 1 modality; 0 have 4–7).
- Untrained Phase 4 fusion head weights (`outputs/models/best_model.pt`) and sliced vision checkpoints (`outputs/models/{mammography,mri,ultrasound,histopathology}/`).
- EHR expert baseline performance (`0.4706` AUC) and Genomic miscalibration (`0.3513` ECE).
- Master notebook synchronization (`BreastCancer_Multimodal_AI_Master.ipynb`).
