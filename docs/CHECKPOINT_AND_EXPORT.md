# Checkpoint Management & Model Export Verification

## 1. Per-Modality Checkpoint Layout (`outputs/checkpoints/phase3/<modality>/`)
Every trained expert persists:
- `best_model.pt` (+ `.json` SHA-256 sidecar): Highest validation monitor score (`roc_auc` or `val_loss`) tie-broken by validation loss.
- `best_accuracy.pt`, `best_roc_auc.pt`, `best_f1.pt`: Metric-specific best checkpoints recorded during `UnimodalTrainer.fit()`.
- `final_model.pt`, `latest_checkpoint.pt`, `optimizer_state.pt`, `scheduler_state.pt`: Full deterministic training resumption states (`maybe_resume`).
- `model_ema.pt`: Exponential Moving Average shadow weights (`decay=0.999`) updated after every optimizer step.
- `config_snapshot.json` & `training_history.csv`: Immutable hyperparameter snapshot and per-epoch convergence log.

## 2. Numerical Parity Export Verification (`src/deployment/exporter.py`)
`export_and_verify_expert` validates every deployment export against eager PyTorch inference using `tolerance = 1e-4`:
1. **TorchScript (`model_torchscript.pt`):** Traced via `torch.jit.trace`, reloaded from disk with `torch.jit.load`, and verified on `(logits, embedding)` outputs (`max_logit_abs_diff <= 1e-4`, SHA-256 hashed in `export_verification.json`). Any export exceeding tolerance is deleted and raises `DeploymentError`.
2. **ONNX (`model.onnx`):** Invokes `torch.onnx.export(..., dynamo=False)` and validates parity via `onnxruntime.InferenceSession` when supported. In environments where `onnx`/`onnxruntime` fail due to mismatched Protobuf runtime (`5.29.6` vs gencode `6.31.1`), the block reason is recorded transparently in `export_verification.json` without emitting unverified ONNX binaries.
