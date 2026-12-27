# Refactored Software Architecture (`MammoSense` / `BreastCancer-Multimodal-AI`)

## 1. Research ML Core (`src/`)
All machine learning models, preprocessing, training, calibration, and explainability live inside `src/` and load configuration from `configs/*.yaml` without hardcoded machine paths.

- `src/discovery/` & `src/validation/`: Dataset scanner and integrity validators.
- `src/utils/`: Custom exceptions (`exceptions.py`), portable root resolution (`paths.py`), YAML loader (`config.py`), logging (`logging.py`), deterministic seeds/device (`reproducibility.py`), and exporters (`export.py`).
- `src/data/`: Leakage-free patient splits (`splits.py`), two-tier cache (`cache.py`), and fold-isolated tabular scaling (`tabular_repository.py`).
- `src/preprocessing/`: Image preprocessing (`image.py`) and tabular/genomic sanitizers (`tabular.py`).
- `src/datasets/`: `MultimodalTensorFactory`, `MultimodalPatientDataset`, and unimodal dataset wrappers.
- `src/models/`: Compact modality encoders (`mammography`, `ultrasound`, `mri`, `histopathology`, `clinical`, `ehr`, `genomic`) and `Unified7ModalityFusionNet` (`fusion/unified_7mod.py`).
- `src/training/`, `src/evaluation/`, `src/calibration/`, `src/explainability/`: Training loops, bootstrap CIs, DeLong/McNemar statistics, Temperature Scaling, Grad-CAM / Grad-CAM++, MC Dropout uncertainty, and permutation SHAP.

## 2. Production SaaS Backend (`backend/app/`)
Clean layered FastAPI backend cleanly separated from ML training scripts:
- `core/`: `BackendSettings` (`.env`-aware), structured logger (`mammosense`), and global JSON exception handlers (`MammoSenseAPIError`, `PayloadValidationError`, `ResourceNotFoundError`, `ModelInferenceError`).
- `api/routes/`: Versionable FastAPI routers for `system` (`/health`), `registry` (`/models`, `/benchmarks`), `presets` (`/presets/{preset_id}`), and `inference` (`/predict`).
- `services/`: Thread-safe `CDSSInferenceService` executing live PyTorch checkpoints from `outputs/final_experiments/`.
- `utils/`: Strict upload byte-size, extension, PIL image verification, and JSON/CSV tabular parsing validators.
- `models/`: Future-ready domain models (`UserRecord`, `PatientRecord`, `ClinicalCaseRecord`, `ModalitySubmissionRecord`, `DiagnosticReportRecord`) prepared for Phase 2 persistence.

## 3. Production SaaS Frontend (`frontend/src/`)
Modular React + TypeScript + Vite architecture:
- `layouts/` (`MainLayout.tsx`), `pages/` (`HomePage`, `AnalyzePage`, `ResearchPage`, `ArchitecturePage`), `components/` (`Navbar`, `Footer`, `ErrorBoundary`).
- `services/api.ts`, `hooks/` (`useHealthStatus`, `useAsyncResource`), `utils/` (`env.ts`, `formatters.ts`), `types/` (`cdss.ts`).
