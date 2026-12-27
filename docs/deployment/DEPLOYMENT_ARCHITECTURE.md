# MammoSense Deployment Architecture

## 1. Local & Container Service Topology
MammoSense deploys as a two-tier web platform backed by frozen verified PyTorch checkpoints in `outputs/final_experiments/`:

1. **FastAPI Inference API (`backend/app/main.py`):**
   - Serves `Unified7ModalityFusionNet` (`outputs/final_experiments/multimodal/final_proposed_7mod.pt`, `85,638` core fusion params, excluding the `14.11M` `GSE45827` unimodal encoder) alongside detached imaging/clinical extractors.
   - Configured via `backend/.env` (`MAMMOSENSE_PORT`, `MAMMOSENSE_CORS_ORIGINS`, `MAMMOSENSE_DEVICE`, `MAMMOSENSE_MC_PASSES`, `MAMMOSENSE_MAX_IMAGE_BYTES`).
   - Run cleanly from repository root (`uvicorn backend.app.main:app --host 127.0.0.1 --port 8000`) or inside `backend/` (`uvicorn app.main:app --host 127.0.0.1 --port 8000`).

2. **React + Vite Static Web Client (`frontend/`):**
   - Built via `npm run build` (`tsc -b && vite build`) into static assets under `frontend/dist/`.
   - Configured via `VITE_API_BASE_URL` and `VITE_API_TIMEOUT_MS` (`frontend/.env.example`).

## 2. Offline CLI / Model Serialization Backends (`src.deployment`)
For headless batch inference without HTTP:
- `src.deployment.MultimodalInferencePipeline` supports `torchscript`, `pytorch`, and `onnx` configured via `configs/evaluation.yaml`.
- CLI entrypoint: `scripts/run_inference.py --input-json <latents.json> --backend torchscript --device cpu`.
