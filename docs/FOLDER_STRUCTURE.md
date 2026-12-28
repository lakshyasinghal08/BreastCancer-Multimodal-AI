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
│       │   └── routes/         # system, auth, patients, cases/reports/workspace/pdf, presets, inference
│       ├── auth/               # PBKDF2-HMAC-SHA256 hashing, HS256 JWT, RBAC guards
│       ├── core/               # BackendSettings, structured logging, global error handlers
│       ├── database/           # SQLite (+ PostgreSQL-ready URL) connection, session, entity repositories
│       ├── models/             # Typed SaaS domain schema definitions
│       ├── schemas/            # Pydantic CDSS & SaaS request/response contracts
│       ├── services/           # Cached CDSSInferenceService + 2-page clinical PDF generator
│       ├── utils/              # Image/tabular payload validators & numeric sanitizers
│       └── main.py             # FastAPI app factory, security headers, CORS & request tracing
├── frontend/                   # MammoSense React + TypeScript + Vite web application
│   ├── .env.example            # Vite API base URL & timeout configuration template
│   └── src/
│       ├── components/         # Navbar, Footer, ProtectedRoute, MissingModalityPanel, CalibrationUncertaintyPanel, ClinicalSafetyBanner, ErrorBoundary
│       ├── context/            # AuthContext (JWT session), ToastContext (accessible aria-live toasts)
│       ├── hooks/              # useAuth, useHealthStatus, useAsyncResource, useToast
│       ├── layouts/            # MainLayout (skip-to-content link, transitions)
│       ├── pages/              # Lazy-loaded routes: Home, Login, Register, Workspace, Patients, Cases, Analyze, Result, Explainability, Reports, Research, Architecture
│       ├── services/           # Centralized HTTP client (MammoSenseApiError, timeout guard, client cache, PDF download)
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
└── tests/                      # Automated Python unittest suite (53 tests)
```
