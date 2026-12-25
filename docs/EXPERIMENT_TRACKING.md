# Experiment Tracking, Telemetry & TensorBoard Integration

## 1. Automatic Experiment Registry (`src/training/callbacks.py`)
Every run instantiated by `UnimodalTrainer` writes a self-contained directory under `outputs/experiments/phase4_unimodal_<modality>/`:
- `experiment_summary.json`: Unique `run_uuid`, `started_at` / `completed_at`, `git_commit_hash` (`git rev-parse HEAD`), `dataset_version` (SHA-256 prefix of `curated_master_manifest.parquet`), `random_seed`, Python/PyTorch/OS versions, hyperparameters, and summary metrics.
- `event_log.json`: Per-epoch execution timeline paired with live CPU %, RAM GB, free disk GB, and CUDA device status from `psutil` / `torch.cuda`.

## 2. TensorBoard & Weight/Gradient/Embedding Logging (`src/training/tensorboard_logger.py`)
`TensorBoardLogger` writes to `outputs/experiments/<id>/tensorboard/`:
- Uses native `torch.utils.tensorboard.SummaryWriter` when `tensorboard` is installed.
- Always persists structured telemetry (`scalars.jsonl` for train/val loss, ROC-AUC, PR-AUC, accuracy, F1, LR, grad norm, CPU/RAM; `weight_grad_stats.jsonl` per-layer parameter/gradient norms; and compressed validation embedding snapshots `*_val_step_*.npz`).
