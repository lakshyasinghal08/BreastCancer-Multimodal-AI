# MammoSense Deployment Architecture

## 1. Local & Container Service Topology
MammoSense deploys as a two-tier SaaS web platform backed by frozen verified PyTorch checkpoints in `outputs/final_experiments/` and local SQLite persistence (`backend/data/mammosense.db`):

1. **FastAPI Inference & SaaS API (`backend/app/main.py`):**
   - Serves `Unified7ModalityFusionNet` (`outputs/final_experiments/multimodal/final_proposed_7mod.pt`, `85,638` core fusion params, excluding the `14.11M` `GSE45827` unimodal encoder) alongside detached imaging/clinical extractors.
   - Configures JWT authentication (`MAMMOSENSE_JWT_SECRET`), database path (`MAMMOSENSE_DATABASE_URL`), CORS (`MAMMOSENSE_CORS_ORIGINS`), device (`cpu`/`cuda`), MC Dropout passes, and upload byte caps via `backend/.env`.
   - Applies HTTP security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, and `Cache-Control: no-store` on authenticated/clinical routes).
   - Run cleanly from repository root (`uvicorn backend.app.main:app --host 127.0.0.1 --port 8000`) or inside `backend/` (`uvicorn app.main:app --host 127.0.0.1 --port 8000`).

2. **React + Vite Code-Split Web Client (`frontend/`):**
   - Built via `npm run build` (`tsc -b && vite build`) with route-level `React.lazy` code splitting into `frontend/dist/`.
   - Configured via `VITE_API_BASE_URL` and `VITE_API_TIMEOUT_MS` (`frontend/.env.example`).

## 2. Offline CLI / Model Serialization Backends (`src.deployment`)
For headless batch inference without HTTP:
- `src.deployment.MultimodalInferencePipeline` supports `torchscript`, `pytorch`, and `onnx` configured via `configs/evaluation.yaml`.
- CLI entrypoint: `scripts/run_inference.py --input-json <latents.json> --backend torchscript --device cpu`.
