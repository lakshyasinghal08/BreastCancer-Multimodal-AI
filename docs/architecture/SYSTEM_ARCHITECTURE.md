# Refactored Software Architecture (`BreastCancer-Multimodal-AI`)

## Package Layout
All operational code lives inside `src/` and loads parameters from `configs/*.yaml` without hardcoded machine paths.

- `src/discovery/` & `src/validation/`: Preserved Phase-1 dataset scanner and integrity validators.
- `src/utils/`: Custom exceptions (`exceptions.py`), portable root resolution (`paths.py`), YAML loader (`config.py`), rotating logs (`logging.py`), deterministic seeds/device (`reproducibility.py`), and OpenXML/CSV/MD/LaTeX/figure exporters (`export.py`).
- `src/data/`: Leakage-free patient splits (`splits.py`), two-tier LRU/disk cache (`cache.py`), and zero-leakage tabular scaling (`tabular_repository.py`).
- `src/preprocessing/`: Image letterboxing/normalization (`image.py`) and tabular/genomic sanitizers (`tabular.py`).
- `src/datasets/`: `MultimodalTensorFactory`, `MultimodalPatientDataset`, `multimodal_collate_fn`, and unimodal dataset wrappers.
- `src/models/`: Modular modality packages (`mammography`, `ultrasound`, `mri`, `histopathology`, `clinical`, `ehr`, `genomic`, `fusion`) and `build_expert_model` / `build_fusion_model` factories.
- `src/training/`: Losses, optimizers/schedulers/AMP/EMA, SHA-256 `CheckpointManager`, early stopping, telemetry tracker, and `MultimodalTrainer`.
- `src/evaluation/`: Classification metrics, bootstrap CIs, DeLong/McNemar tests, and empirical wall-clock profiler.
- `src/calibration/`: Post-hoc `TemperatureScaler` (bounded NLL optimization) and ECE/MCE/ACE/Brier computation.
- `src/explainability/`: PyTorch hook-based `GradCAM`, Riemann Integrated Gradients, and transformer attention rollout.
- `src/deployment/`: Real PyTorch/TorchScript/ONNX checkpoint loaders and `MultimodalInferencePipeline`.
- `src/visualization/`: Matplotlib helpers consuming real measured arrays only.
