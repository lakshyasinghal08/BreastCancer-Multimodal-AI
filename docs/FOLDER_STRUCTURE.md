# MammoSense Repository Folder Structure

```text
BreastCancer-Multimodal-AI/
├── backend/                    # Production FastAPI CDSS API server
│   ├── .env.example            # Backend environment configuration template
│   ├── requirements.txt        # Backend runtime dependencies
│   ├── live_server_smoke.py    # Live Uvicorn HTTP verification runner
│   ├── smoke_test.py           # FastAPI TestClient verification helper
│   └── app/
│       ├── api/                # Modular APIRouter endpoints (/health, /models, /benchmarks, /presets, /predict)
│       ├── core/               # BackendSettings, structured logging, global exception handlers
│       ├── models/             # Future-ready DB domain schemas (users, patients, cases, reports)
│       ├── schemas/            # Pydantic response & error models
│       ├── services/           # CDSSInferenceService wired to real PyTorch checkpoints
│       ├── utils/              # Image & tabular payload validation + sanitization
│       └── main.py             # FastAPI app factory & middleware
├── frontend/                   # MammoSense React + TypeScript + Vite web client
│   ├── .env.example            # Vite API base URL & timeout configuration template
│   └── src/
│       ├── components/         # Navbar, Footer, ErrorBoundary, RetryableError, PageSkeleton
│       ├── hooks/              # useHealthStatus, useAsyncResource
│       ├── layouts/            # MainLayout shell
│       ├── pages/              # HomePage, AnalyzePage, ResearchPage, ArchitecturePage
│       ├── services/           # Normalized HTTP API client (MammoSenseApiError, timeout guard)
│       ├── types/              # TypeScript contracts
│       └── utils/              # Env config & base64/numeric formatters
├── configs/                    # YAML runtime & data configuration
├── datasets/                   # Immutable real multi-cohort datasets (read-only)
├── docs/                       # API, architecture, deployment & research phase documentation
├── outputs/
│   ├── final_experiments/      # Verified unimodal, dual-modal, unified 7-mod & evaluation artifacts
│   ├── splits/                 # Disjoint patient-level & TCGA 5-fold CV split manifests
│   └── tables/                 # curated_master_manifest.parquet
├── scripts/                    # Phase 1-6 pipeline, training & repository validation scripts
├── src/                        # Core PyTorch encoders, fusion models, XAI, calibration & profiler
└── tests/                      # Automated Python unittest suite
```
