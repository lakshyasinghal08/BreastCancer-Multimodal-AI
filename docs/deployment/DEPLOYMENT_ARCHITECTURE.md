# Deployment Architecture (`src.deployment`)

## Supported Backends
`src.deployment.MultimodalInferencePipeline` supports three execution backends configured via `configs/evaluation.yaml`:
1. `torchscript`: Loads `outputs/models/best_model_scripted.pt` via `torch.jit.load`.
2. `pytorch`: Instantiates `BreastCancerMultimodalFusionNetwork` from `configs/models.yaml` and loads checkpoint weights.
3. `onnx`: Instantiates an `onnxruntime.InferenceSession` when `onnxruntime` is installed.

## CLI Entrypoints
- `scripts/run_inference.py --input-json <latents.json> --backend torchscript --device cpu`
- `outputs/deployment/offline_inference_engine.py` (thin compatibility adapter delegating directly to `src.deployment.inference`).

## Phase 2 Prerequisite
Before clinical or empirical validation, all fusion and vision expert weights must be retrained cleanly using `src.training.MultimodalTrainer` because the historical Phase 4 checkpoint holds untrained fusion parameters.
