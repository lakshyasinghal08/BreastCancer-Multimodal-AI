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
- `auth/`: Salted PBKDF2-HMAC-SHA256 (`310,000` iterations) password hashing, HS256 JWT tokens, and RBAC dependencies (`doctor`, `researcher`, `admin`).
- `database/`: SQLite persistence (`backend/data/mammosense.db`, WAL + foreign keys) with PostgreSQL-ready URL configuration and repositories for `User`, `Patient`, `ClinicalCase`, `DiagnosticReport`.
- `demo/`: Modular isolated Sample Dataset Engine (`sample_data.py`, `demo_cases.py`, `demo_repository.py`, `demo_loader.py`) serving 10 synthetic personas (`Patient A`–`Patient J`) mapped strictly onto real held-out test presets with deterministic in-memory caching and zero SQLite writes.
- `api/routes/`: Modular routers for `system` (`/health`, `/ready`, `/system/status`), `auth`, `patients`, `cases` / `reports` / `explainability` / `workspace/summary` / `pdf`, `demo` (`/demo/cases`, `/demo/run/{id}`, `/demo/report/{id}`, `/demo/explainability/{id}`), `assistant` (`/assistant/report/{id}`, `/assistant/chat/{id}`, `/assistant/demo/*`), `counterfactual` (`/explainability/counterfactual/{id}`, `/explainability/simulation/{id}`, `/explainability/modality-impact/{id}`), `research` (`/research/metrics`, `/research/comparison`, `/research/ablation`, `/research/missing-modality`, `/research/dataset`), `registry` (`/models`, `/benchmarks`), `presets`, and `inference` (`/predict`).
- `services/`: Thread-safe cached `CDSSInferenceService` executing live PyTorch checkpoints + `DemoService` + `ClinicalAssistantService` (grounded reasoning, reliability grading, counter-evidence & safety-filtered Q&A) + `CounterfactualService` (live PyTorch counterfactuals, what-if simulation & modality sensitivity) + `ResearchService` (frozen Phase 1–6 metrics, ROC/PR curves, calibration bins, ablations & anonymized cohort stats) + `pdf_service.py` rendering privacy-safe 2-page PDF reports.
- `utils/`: Strict upload byte-size, extension, PIL image verification, and JSON/CSV tabular parsing validators.

## 3. Production SaaS Frontend (`frontend/src/`)
Code-split React + TypeScript + Vite architecture:
- `context/` & `hooks/`: `AuthContext` (JWT session management), `ToastContext` (`aria-live` feedback), `useResearchDemo` (one-click flagship demo runner), `useHealthStatus`, `useAsyncResource`.
- `layouts/` (`MainLayout.tsx` with skip-to-content link, transitions & `GuidedTour`) & `components/` (`Navbar`, `Footer`, `SampleCaseModal`, `GuidedTour`, `clinical-assistant/*`, `research/*`, `explainability/*`, `ProtectedRoute`, `MissingModalityPanel`, `CalibrationUncertaintyPanel`, `ClinicalSafetyBanner`, `ErrorBoundary`).
- `pages/` (lazy-loaded with `lazyWithRetry`): `HomePage`, `DemoPatientsPage` (`/demo-patients`), `LoginPage`, `RegisterPage`, `WorkspacePage`, `PatientsPage`, `CasesPage`, `AnalyzePage`, `ResultPage`, `ExplainabilityPage`, `AdvancedExplainabilityPage` (`/advanced-explainability`), `ReportsPage`, `ResearchPage`, `ResearchDashboardPage` (`/research-dashboard`), `DatasetExplorerPage` (`/dataset-explorer`), `ArchitecturePage`, `SystemStatusPage`, `ProfilePage`.
- `services/api.ts`: Centralized HTTP client with request timeout, transient cold-start retries, client-side caching (`models`, `benchmarks`, `demo/cases`), and Blob PDF downloads.
