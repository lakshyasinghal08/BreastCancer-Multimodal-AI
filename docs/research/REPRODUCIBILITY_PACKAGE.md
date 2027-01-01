# MammoSense Scientific Reproducibility Package (Module 9)

**Reproducibility Status:** Deterministic seed (`42`), fold-isolated tabular transforms, immutable raw datasets (`datasets/`), frozen evaluation checkpoints (`outputs/final_experiments/`), and automated verification test suite (`81/81` tests passing).

---

## 1. Verified Hardware & Software Environment

| Component | Verified Value |
|---|---|
| Operating System | Windows 11 (`Windows-11-10.0.26300-SP0`) |
| Processor | `Intel64 Family 6 Model 154 Stepping 3, GenuineIntel` (`12` logical cores) |
| Compute Device | CPU (`torch.cuda.is_available() == False`; GPU latency reported as `N/A (CPU-only host)`) |
| Python & PyTorch | Python `3.13.9`, PyTorch `2.14.1+cpu` (`torch.use_deterministic_algorithms(True)`) |
| Scientific Stack | `numpy==2.5.1`, `pandas==3.0.6`, `scipy==1.18.1`, `pillow==12.3.0`, `pyarrow`, `matplotlib` |
| Backend / Web Stack | `fastapi`, `uvicorn`, `sqlalchemy`, `pydantic`, React + TypeScript + Vite (`113` modules) |
| Random Seed | `42` (`configs/default.yaml -> project.random_seed`) |

---

## 2. Frozen Artifact & Checkpoint Inventory

- **Configuration Truth:** `configs/default.yaml`, `configs/data.yaml`, `configs/models.yaml`, `configs/training.yaml`, `configs/evaluation.yaml`.
- **Phase 1 Manifest & Splits:** `outputs/tables/curated_master_manifest.parquet`, `outputs/splits/{train,validation,test}.parquet`, `outputs/splits/tcga_paired_multimodal_splits.parquet`, `outputs/final_experiments/phase1_audit_report.json`.
- **Phase 2 Fold-Isolated Caches:** `outputs/final_experiments/phase2_embeddings/{mammography,ultrasound,histopathology_idc,clinical_wbcd,ehr_brca,genomic_gse45827,tcga_mri,tcga_svs}_embeddings.{pt,parquet}` and `tcga_fold_{0..4}_embeddings.{pt,parquet}`.
- **Phase 3–4 Frozen Checkpoints:** `outputs/final_experiments/multimodal/final_proposed_7mod.pt`, `final_proposed_model.pt`, `final_proposed_config.json`, `{proposed_folds,concat_baseline,late_fusion}/fold_{0..4}_model.pt`, `unimodal/*/best_model.pt`, `dual_modal/*/best_model.pt`.
- **Canonical Results & XAI Tables:** `outputs/final_experiments/master_results_table.csv`, `multimodal/{multimodal_comparison,rna_pca16_ablation}.csv`, `evaluation/{missing_modality_ablations,busi_ultrasound_noise,calibration_uncertainty_summary,clinical_triage_summary,efficiency_profiling,statistical_validation}.csv`, and `evaluation/xai/{modality_attention_weights,faithfulness_ablation,shap_clinical_wbcd,shap_tcga_ehr,shap_tcga_rna_cnv}.csv`.

---

## 3. Exact Re-Execution & Verification Commands

> **Frozen Checkpoint Rule:** Do not retrain checkpoints when verifying publication metrics. All inference, XAI, profiling, statistical, and application tests can be verified read-only against the frozen checkpoints below.

```powershell
# 1. Verify complete codebase integrity (81 unit, API, inference & security tests)
python -m unittest discover -s d:\BreastCancer-Multimodal-AI\tests -p "test_*.py" -v

# 2. Verify live FastAPI backend startup & real checkpoint inference
python -m backend.live_server_smoke

# 3. Verify frontend TypeScript & Vite production bundle
cd d:\BreastCancer-Multimodal-AI\frontend
npm run build

# 4. (Optional Read-Only Audit) Re-run Phase 6 profiling & DeLong/McNemar statistics
cd d:\BreastCancer-Multimodal-AI
python scripts/run_phase6_final_audit.py
```

---

## 4. Production Deployment Architecture Summary

- **Backend (Render — `render.yaml`):** FastAPI service executing real PyTorch CPU inference (`Unified7ModalityFusionNet` + detached encoders), JWT authentication, SQLite patient/case/audit logging, clinical report PDF generation, and What-If / Counterfactual simulation endpoints (`/health`, `/demo/cases`, `/predict`, `/what-if`, `/xai`).
- **Frontend (Vercel — `vercel.json`):** React + TypeScript + Vite SPA with chunk recovery, protected clinician workspace, interactive Explainability/Uncertainty visualizations, and Research Validation showcase reading strictly from live API responses.
