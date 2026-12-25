# Repository Refactoring Report

## 1. Objective & Scope Guardrails
This refactoring recovered the software architecture of `BreastCancer-Multimodal-AI` into a modular, YAML-configured, portable Python package without training models, evaluating models, generating scientific figures/reports, or modifying raw datasets, genuine checkpoints, Phase-1 validation code, split manifests, or historical logs.

## 2. New Modular Package Architecture
- `configs/`: Active YAML configurations (`default.yaml`, `data.yaml`, `models.yaml`, `training.yaml`, `evaluation.yaml`).
- `pyproject.toml`: PEP 621 package specification (`src*`), pytest, ruff, black, isort, mypy settings.
- `src/`:
  - `src/discovery/` & `src/validation/` *(Phase-1 preserved unmodified)*
  - `src/utils/`: `exceptions.py`, `paths.py`, `config.py`, `logging.py`, `reproducibility.py`, `export.py`
  - `src/data/`: `splits.py`, `cache.py`, `tabular_repository.py`
  - `src/preprocessing/`: `image.py`, `tabular.py`
  - `src/datasets/`: `package.py`, `patient_dataset.py`
  - `src/models/`: `common.py`, `clinical/`, `ehr/`, `genomic/`, `mammography/`, `ultrasound/`, `mri/`, `histopathology/`, `fusion/` (`cross_attention.py`, `lightweight_multimodal.py`), plus registry `__init__.py`
  - `src/training/`: `losses.py`, `optimization.py`, `checkpoints.py`, `callbacks.py`, `trainer.py`
  - `src/evaluation/`: `metrics.py`, `statistics.py` (DeLong, McNemar), `profiler.py`
  - `src/calibration/`: `temperature_scaling.py` (ECE/MCE/ACE/Brier, bounded NLL `TemperatureScaler`)
  - `src/explainability/`: `gradcam.py`, `integrated_gradients.py`, `attention.py`
  - `src/deployment/`: `loader.py`, `inference.py`
  - `src/visualization/`: `plots.py`
- `scripts/`: `validate_repository.py`, `run_inference.py`
- `tests/`: `test_config.py`, `test_paths.py`, `test_utils.py`, `test_datasets.py`, `test_splits.py`, `test_checkpoints.py`
- `docs/`: `architecture/SYSTEM_ARCHITECTURE.md`, `deployment/DEPLOYMENT_ARCHITECTURE.md`, `reproducibility/REPRODUCIBILITY_CONTRACT.md`, plus preserved `docs/phase_reports/`.

## 3. Files Moved & Archived (`archive/` — Zero Historical Deletions)
- `scratch/` (136 legacy scripts, `mpl_config/`, `test_pptx.pptx`) -> `archive/scratch_legacy/`
- Root mirror directories (`figures/`, `tables/`, `reports/`, `models/`) -> `archive/root_mirrors/` (canonical files remain intact in `outputs/`)
- Exact duplicate `outputs/certification/final/` -> `archive/duplicate_certification/final/`
- Obsolete experiment init stubs (`outputs/experiments/EXP_*`, `run_init_*`, `P3_Part3_Training`, `Phase3_Part3.3_Multimodal_Training`, `template_run_01`) -> `archive/experiments_legacy/`
- Legacy mock `outputs/deployment/offline_inference_engine.py` -> `archive/legacy_deployment/offline_inference_engine_mock.py` (replaced by thin wrapper delegating to `src.deployment.inference`)
- Legacy cache `.bin` -> `archive/legacy_cache/`

## 4. Duplicated Code Eliminated & Utilities Created
- Replaced 25+ copy-pasted OpenXML `.xlsx`, CSV/MD/LaTeX table, and 300-DPI figure exporters with `src.utils.export`.
- Replaced inline `ConvBlock`, `ResidualMLPBlock`, `LightweightVisionEncoder`, and expert encoder redefinitions across `scratch/` with canonical `src/models/*` modules.
- Replaced hardcoded `D:\BreastCancer-Multimodal-AI` path strings across modules with `src.utils.paths.get_project_root()` + `BCA_BASE_DIR` env override.
- Replaced `print()` diagnostics in deployment/validation scripts with `RotatingFileHandler` structured logging (`src.utils.logging`).
- Updated `requirements.txt` & `environment.yml` to include `networkx`, `psutil`, `pyarrow`, and `tabulate`.

## 5. Remaining Technical Debt & Modules Requiring Phase 2 Scientific Execution
- `src/discovery/` and `src/validation/` retain minor unused imports because Phase-1 files were preserved unmodified per policy.
- `BreastCancer_Multimodal_AI_Master.ipynb` working tree remains unrecovered vs. committed `HEAD` (must be reconciled and rebuilt around `src/` in Phase 2).
- `outputs/splits/*.parquet` omits `Dataset_BUSI_with_GT` (780 ultrasound samples) and pairs <=3 modalities per patient (`0` with 4–7).
- `outputs/models/best_model.pt` (`57.97 MB`) and extracted vision checkpoints (`mammography/`, `mri/`, `ultrasound/`, `histopathology/`) require genuine retraining in Phase 2 (`src.training`, `src.models.fusion`, `src.models.{mammography,mri,ultrasound,histopathology}`), followed by genuine `src.evaluation`, `src.calibration`, and `src.explainability` runs and full documentation/manuscript rewrite (`outputs/paper/`, `outputs/supplementary/`, `outputs/submission_package/`).
- `onnxruntime` and `pytest` CLI packages are absent in the current Anaconda runtime (`unittest` executes all tests cleanly; `onnx` backend requires `onnxruntime` installation).
