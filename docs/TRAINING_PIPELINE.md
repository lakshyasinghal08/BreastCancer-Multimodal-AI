# Standalone Unimodal Training Pipeline

## 1. Execution Flow (`scripts/run_phase4_unimodal_experts.py`)
```
outputs/tables/curated_master_manifest.parquet + outputs/splits/{train,validation,test}.parquet
   ├── 1. Pre-Training Audit (src/training/pretraining_audit.py)
   │      -> Verifies zero leakage, corrupted exclusions (83 MRI slices), sample & label counts
   ├── 2. Standalone Training (src/training/unimodal_trainer.py)
   │      -> Configurable backbone (configs/models.yaml) & hyperparameters (configs/training.yaml)
   │      -> Class-weighted Label Smoothing loss, AdamW parameter groups, Cosine/OneCycle/WarmupCosine LR
   │      -> Gradient accumulation, gradient clipping, ModelEMA, early stopping, deterministic resume
   │      -> Saves best_model.pt, best_accuracy.pt, best_roc_auc.pt, best_f1.pt, final_model.pt, model_ema.pt
   ├── 3. Experiment & TensorBoard Telemetry (src/training/callbacks.py, tensorboard_logger.py)
   │      -> UUID, git hash, dataset hash, CPU/RAM/Disk metrics, weight/grad stats, validation embeddings
   ├── 4. Parity Export & Explainability Hooks (src/deployment/exporter.py, explainability/hooks.py)
   │      -> TorchScript trace + reload parity check (tolerance=1e-4) + CAM hook verification
   ├── 5. Tabular 5-Fold Cross-Validation (src/training/cross_validation.py)
   │      -> Leakage-free per-fold TabularFeatureEncoder fitting for Clinical, EHR, Genomic
   └── 6. Plots, Comparison Tables & Dashboard (src/visualization/phase4_training_plots.py)
          -> 300 DPI PNG/SVG/PDF learning curves, ROC, PR, confusion matrices, CV bars & dashboard
```

## 2. Running Individual or Full Experts
```powershell
D:\Users\singh\anaconda3\python.exe scripts\run_phase4_unimodal_experts.py
D:\Users\singh\anaconda3\python.exe -m unittest discover -s tests -v
```
