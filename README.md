# MammoSense — Missing-Modality-Resilient, Lightweight & Explainable Multimodal Deep Learning for Breast Cancer Diagnosis

**MammoSense** is a reproducible, research-backed Clinical Decision Support System (CDSS) SaaS platform integrating seven breast oncology modalities with dynamic binary availability masking ($M_i$), stochastic Modality Dropout, fold-isolated genomic PCA compression, decoupled task heads, post-hoc Temperature Scaling, Monte Carlo Dropout uncertainty estimation, and verified XAI faithfulness.

> **Clinical Safety Notice:** Research decision-support prototype only — not a replacement for certified radiologists, pathologists, or multidisciplinary tumor boards. Every reported metric and live inference output originates strictly from local datasets in `datasets/` and verified PyTorch checkpoints in `outputs/final_experiments/`.

---

## 1. Real Cohort Audit & Two-Track Scientific Framing

Unpaired public cohorts are **never** synthetically combined at the patient level. All **2,685** verified clean patients (`train=1890 / val=404 / test=405`, `0` cross-split patient overlap, collision-free namespaces `CBIS_P_*`, `BUSI_*`, `HISTO_*`, `CLIN_*`, `GSE_*`, `TCGA-*`) follow strict patient-disjoint evaluation:

- **Track A — Unimodal Diagnostic & Molecular Benchmarks (`k = 1`):** Independent screening cohorts (`CBIS-DDSM`, `BUSI`, `Histopathology IDC`, `WBCD Clinical`, `GSE45827 Genomic`) plus `EHR BRCA` survival.
- **Track B — Paired Multimodal `TCGA-BRCA` Cohort (`N = 122`, `k = 2..4`):** Real patients having paired `Histopathology SVS` (`115/122`), `Breast MRI` (`122/122`), `RNA_CNV` (`122/122`, compressed via train-only `PCA-16`), and `EHR BRCA` (`47/122`), predicting pathologic T-stage (`T1` vs `T2+`) under 5-fold patient-level stratified CV.
- **Decoupled Task Heads:** `Unified7ModalityFusionNet` maintains three separate classification heads (`head_diagnosis`, `head_t_stage`, `head_survival`) on top of the shared gated latent vector $z_{\text{fused}}$ to prevent cross-cohort dataset-origin shortcuts.

---

## 2. Verified Diagnostic & Staging Benchmarks (`outputs/final_experiments/master_results_table.csv`)

### Part A — Unimodal Experts & TCGA CV Baselines

| Cohort / Model | Protocol (`n`) | Accuracy | F1-Score | ROC-AUC | PR-AUC | Params (`MB`) | Checkpoint |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `Clinical WBCD` | Patient Test (`85`) | `0.9412` | `0.9254` | `0.9882` | `0.9872` | `43,490` (`0.166`) | `outputs/final_experiments/unimodal/clinical_wbcd/best_model.pt` |
| `Genomic GSE45827` | Patient Test (`22`) | `0.8636` | `0.9231` | `1.0000` | `1.0000` | `14,114,568` (`53.843`) | `outputs/final_experiments/unimodal/genomic_gse45827/best_model.pt` |
| `Histopathology IDC` | Patient Test (`544`) | `0.8070` | `0.8094` | `0.8838` | `0.8799` | `153,650` (`0.586`) | `outputs/final_experiments/unimodal/histopathology_idc/best_model.pt` |
| `BUSI Ultrasound` | Patient Test (`116`) | `0.7845` | `0.5283` | `0.7689` | `0.5093` | `153,362` (`0.585`) | `outputs/final_experiments/unimodal/ultrasound/best_model.pt` |
| `EHR BRCA (Survival)` | Patient Test (`48`) | `0.7500` | `0.5000` | `0.6125` | `0.2950` | `63,618` (`0.243`) | `outputs/final_experiments/unimodal/ehr_brca/best_model.pt` |
| `CBIS-DDSM Mammography` | Patient Test (`135`) | `0.5852` | `0.2000` | `0.5700` | `0.5491` | `153,362` (`0.585`) | `outputs/final_experiments/unimodal/mammography/best_model.pt` |
| `TCGA Breast MRI (Slices)` | Slice Test (`288`) | `0.5556` | `0.6735` | `0.4808` | `0.6436` | `153,362` (`0.585`) | `outputs/final_experiments/unimodal/mri/best_model.pt` |
| `TCGA EHR-33 (T-Stage)` | 5-Fold CV (`47`) | `0.7021` | `0.7407` | `0.7331` (`0.7194±0.1719`) | `0.7516` | `23,170` (`0.088`) | `outputs/final_experiments/unimodal/tcga_ehr_33/best_model.pt` |
| `TCGA MRI (T-Stage)` | 5-Fold CV (`122`) | `0.6557` | `0.7000` | `0.6522` (`0.6361±0.1017`) | `0.7347` | `8,514` (`0.032`) | `outputs/final_experiments/unimodal/tcga_mri/best_model.pt` |
| `TCGA RNA_CNV-331` | 5-Fold CV (`122`) | `0.5574` | `0.6087` | `0.4825` (`0.5125±0.1483`) | `0.5590` | `68,034` (`0.260`) | `outputs/final_experiments/unimodal/tcga_rna_cnv_331/best_model.pt` |
| `TCGA SVS (T-Stage)` | 5-Fold CV (`115`) | `0.5304` | `0.5970` | `0.4790` (`0.5091±0.1581`) | `0.5909` | `8,514` (`0.032`) | `outputs/final_experiments/unimodal/tcga_svs/best_model.pt` |

### Part B & C — Paired Dual-Modal vs. 7-Modality Fusion (`TCGA-BRCA` 5-Fold CV, `T1 vs T2+`)

| Track & Model (`pca_16` Active for Fusion) | `n` | CV ROC-AUC (Mean ± SD) | OOF ROC-AUC | OOF PR-AUC | OOF Acc | OOF F1 | Params (`MB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dual: MRI + Histopathology (SVS)` | `115` | `0.6432 ± 0.0807` | `0.6270` | `0.6949` | `0.6000` | `0.6567` | `325,003` (`1.240`) |
| `Dual: Histopathology + EHR (33)` | `41` | `0.6017 ± 0.2651` | `0.6250` | `0.7594` | `0.5854` | `0.6222` | `339,659` (`1.296`) |
| `Dual: MRI + EHR (33)` | `47` | `0.5917 ± 0.2092` | `0.6165` | `0.6226` | `0.6596` | `0.7333` | `339,659` (`1.296`) |
| `Dual: RNA_CNV (331) + EHR (33)` | `47` | `0.6556 ± 0.1091` | `0.6147` | `0.6376` | `0.6383` | `0.7119` | `399,179` (`1.523`) |
| `Dual: Histopathology + RNA_CNV (331)` | `115` | `0.4451 ± 0.1533` | `0.4703` | `0.6433` | `0.4870` | `0.6040` | `384,523` (`1.467`) |
| `Dual: MRI + RNA_CNV (331)` | `122` | `0.4531 ± 0.0782` | `0.4600` | `0.5995` | `0.4508` | `0.5621` | `384,523` (`1.467`) |
| `Exp 2: ConcatFusionNet (pca_16)` | `122` | `0.5007 ± 0.1731` | `0.4461` | `0.5619` | `0.5082` | `0.5833` | `157,442` (`0.601`) |
| `Exp 3: LateFusionEnsemble (pca_16)` | `122` | `0.5235 ± 0.1091` | `0.5031` | `0.5872` | `0.4836` | `0.5655` | `93,454` (`0.356`) |
| **`Exp 4: Proposed Unified 7-Mod (pca_16)`** | **`122`** | **`0.5701 ± 0.1027`** | **`0.5286`** (`[0.4204, 0.6329]`) | **`0.6426`** | **`0.5656`** | **`0.6443`** | **`85,638` (`0.327`)** |

- **Unified Multi-Task Verification (`final_proposed_7mod.pt`):**
  - `Head A (diagnosis)` held-out patient test (`n = 342`): `ROC-AUC = 0.8822`, `PR-AUC = 0.8873`, `Accuracy = 0.7865`, `F1 = 0.7559`
  - `Head B (t_stage)` 5-fold TCGA CV (`n = 122`): `CV ROC-AUC = 0.5701 ± 0.1027`, `OOF ROC-AUC = 0.5286`, `OOF F1 = 0.6443`
  - `Head C (survival)` held-out `EHR BRCA` test (`n = 48`): `ROC-AUC = 0.5798`, `PR-AUC = 0.4109`

---

## 3. Calibration, XAI Faithfulness, Missing-Modality Resilience & Efficiency

- **Calibration (`TemperatureScaler` val-fit + `MC Dropout M=20`):** ECE drops `0.3408 -> 0.1250`, Brier drops `0.3723 -> 0.2615`, NLL drops `1.3665 -> 0.7203`; 3-tier clinical triage classifies `21.31%` AutoReport (`26`), `31.97%` StandardReview (`39`), and `46.72%` EscalateUncertain (`57`).
- **XAI Faithfulness (`faithfulness_ablation.csv`):** Masking highest-weighted active modality (`w_max`) shifts probability by `0.304865 ± 0.294894` (`36.07%` decision flips) vs `0.011480 ± 0.023583` (`0.82%` flips) when masking `w_min`; `max_weight_when_absent == 0.0` strictly.
- **Missing-Modality Retention:** `Proposed 7-Mod` retains `99.68%` AUC (`drop_histopathology`), `98.21%` (`drop_ehr`), `101.81%` (`svs_only`), `112.51%` (`mri_only`), `113.08%` (`svs_plus_mri`), and `117.24%` (`drop_rna_cnv` -> `0.6197` ROC-AUC).
- **Detached Efficiency (`final_proposed_7mod.pt`):** `0.0856M` params (`0.327 MB`), `0.4356 MFLOPs` (`0.000436 GFLOPs`), `1.579 ms` CPU mean latency (`2.601 ms` p95).

---

## 4. MammoSense SaaS Platform Architecture

```text
backend/
├── .env.example             # Environment variable template (CORS, JWT, DB URL, device, payload limits)
├── requirements.txt         # FastAPI, PyJWT & PyTorch inference dependencies
├── live_server_smoke.py     # End-to-end Uvicorn HTTP smoke test
└── app/
    ├── api/                 # Modular FastAPI routers (auth, patients, cases, reports, explainability, inference)
    ├── auth/                # Salted PBKDF2-HMAC-SHA256 hashing, HS256 JWT & RBAC guards
    ├── core/                # Environment settings, structured logging, global exception handlers
    ├── database/            # SQLite (+ PostgreSQL-ready URL) persistence & repositories
    ├── models/              # SaaS domain entities (users, patients, cases, reports)
    ├── schemas/             # Typed Pydantic request/response contracts
    ├── services/            # Cached CDSSInferenceService + 2-page Clinical PDF generator
    ├── utils/               # Image/tabular payload validators & numeric sanitizers
    └── main.py              # FastAPI app factory, security headers, CORS, request tracing, lifespan

frontend/
├── .env.example             # Vite API URL & timeout template
└── src/
    ├── components/          # Navbar, Footer, ProtectedRoute, MissingModalityPanel, CalibrationUncertaintyPanel, ClinicalSafetyBanner, ErrorBoundary
    ├── context/             # AuthContext (JWT session), ToastContext (notifications)
    ├── hooks/               # useAuth, useHealthStatus, useAsyncResource, useToast
    ├── layouts/             # MainLayout shell with skip-link & route transitions
    ├── pages/               # Code-split SaaS pages (Home, Login, Register, Workspace, Patients, Cases, Analyze, Result, Explainability, Reports, Research, Architecture)
    ├── services/            # Centralized HTTP client (MammoSenseApiError, caching & PDF export)
    ├── types/               # TypeScript contracts
    └── utils/               # Env config, upload validators & base64/metric formatters

configs/                     # YAML research & data configuration
datasets/                    # Immutable real clinical, imaging & omics datasets
docs/                        # API, architecture, deployment & phase reports
outputs/                     # Verified splits, tables, checkpoints & final_experiments
scripts/                     # Phase 1-6 pipeline & validation scripts
src/                         # Core PyTorch encoders, fusion, XAI, calibration & profiler
tests/                       # Automated unit test suite
```

---

## 5. Setup & Execution

### Environment Configuration (Optional)
- Copy `backend/.env.example` to `backend/.env` if customizing ports, CORS origins, device (`cpu`/`cuda`), or payload limits.
- Copy `frontend/.env.example` to `frontend/.env.local` if pointing Vite to a non-default API URL (`VITE_API_BASE_URL`).

### Launch MammoSense Locally (Two Terminals)

```bash
# Terminal 1 — FastAPI Backend (from repository root)
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

```bash
# Terminal 2 — React + TypeScript Frontend
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

### Run Verification & Tests

```bash
# Python backend & ML pipeline unit test suite
python -m unittest discover -s tests -v

# Live Uvicorn HTTP smoke test
python -m backend.live_server_smoke

# Frontend TypeScript check & production build
cd frontend
npm run build
```

See [docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md) for endpoint schemas and [docs/deployment/DEPLOYMENT_ARCHITECTURE.md](docs/deployment/DEPLOYMENT_ARCHITECTURE.md) for deployment notes.
