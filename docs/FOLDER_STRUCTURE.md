# MammoSense Repository Folder Structure

```text
BreastCancer-Multimodal-AI/
├── backend/                    # Production FastAPI CDSS SaaS server
│   ├── .env.example            # Backend environment config (CORS, JWT, DB URL, payload limits)
│   ├── requirements.txt        # Backend runtime dependencies (FastAPI, PyJWT, PyTorch)
│   ├── live_server_smoke.py    # Live Uvicorn HTTP smoke verification runner
│   ├── smoke_test.py           # FastAPI TestClient verification helper
│   └── app/
│       ├── api/
│       │   ├── deps.py         # Service dependency provider
│       │   └── routes/         # system, auth, patients, cases/reports/pdf, demo, assistant, research, presets, inference
│       ├── auth/               # PBKDF2-HMAC-SHA256 hashing, PyJWT, RBAC guards
│       ├── core/               # BackendSettings, structured logging, global error handlers
│       ├── database/           # SQLite (+ PostgreSQL-ready URL) connection, session, entity repositories
│       ├── demo/               # Isolated read-only sample system (sample_data.py, demo_cases.py, demo_repository.py, demo_loader.py)
│       ├── models/             # Typed SaaS domain schema definitions
│       ├── schemas/            # Pydantic CDSS, SaaS, AI Assistant & Research Validation contracts
│       ├── services/           # CDSSInferenceService, DemoService, ClinicalAssistantService, ResearchService & 2-page PDF generator
│       ├── utils/              # Image/tabular payload validators & numeric sanitizers
│       └── main.py             # FastAPI app factory, security headers, CORS & request tracing
├── frontend/                   # MammoSense React + TypeScript + Vite web application
│   ├── .env.example            # Vite API base URL & timeout configuration template
│   └── src/
│       ├── components/         # Navbar, Footer, SampleCaseModal, GuidedTour, clinical-assistant/*, research/*, ProtectedRoute, ErrorBoundary
│       ├── context/            # AuthContext (JWT session), ToastContext (accessible aria-live toasts)
│       ├── hooks/              # useAuth, useResearchDemo, useHealthStatus, useAsyncResource, useToast
│       ├── layouts/            # MainLayout (skip-to-content link, GuidedTour, transitions)
│       ├── pages/              # Lazy-loaded routes: Home, DemoPatients, Login, Register, Workspace, Patients, Cases, Analyze, Result, Explainability, Reports, Research, ResearchDashboard, DatasetExplorer, Architecture, SystemStatus, Profile
│       ├── services/           # Centralized HTTP client (MammoSenseApiError, timeout guard, client cache, Blob PDF downloads)
│       ├── types/              # TypeScript contracts
│       └── utils/              # Env config, client upload validators & metric formatters
├── configs/                    # YAML runtime & data configuration
├── datasets/                   # Immutable real multi-cohort datasets (read-only)
├── docs/                       # API, architecture, deployment & phase reports
├── outputs/
│   ├── final_experiments/      # Verified unimodal, dual-modal, unified 7-mod & evaluation artifacts
│   ├── splits/                 # Disjoint patient-level & TCGA 5-fold CV split manifests
│   └── tables/                 # curated_master_manifest.parquet
├── scripts/                    # Phase 1-6 pipeline, training & repository validation scripts
├── src/                        # Core PyTorch encoders, fusion models, XAI, calibration & profiler
└── tests/                      # Automated Python unittest suite (CDSS, Demo & AI Assistant tests)
```
