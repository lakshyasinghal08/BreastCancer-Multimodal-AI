# MammoSense

### Missing-Modality-Resilient, Lightweight, Explainable Multimodal Deep Learning Breast Cancer Diagnostic Platform

[![Python](https://img.shields.io/badge/Python-3.10%2B-0f172a?style=flat-square)](#7-installation-environment-setup--quick-start)
[![PyTorch](https://img.shields.io/badge/PyTorch-Unified%207--Mod%20Fusion-1e3a8a?style=flat-square)](#2-research-contribution)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI%20%2B%20SQLite-059669?style=flat-square)](#3-system-architecture)
[![React](https://img.shields.io/badge/Frontend-React%2019%20%2B%20TypeScript-0284c7?style=flat-square)](#3-system-architecture)
[![License: MIT](https://img.shields.io/badge/License-MIT-334155?style=flat-square)](LICENSE)

> **Clinical Safety & Research Notice:** MammoSense is a research Clinical Decision Support System (CDSS) prototype and is **not** approved for standalone clinical diagnosis. Every model prediction, triage tier, calibration score, and explanation must be reviewed by a certified radiologist, pathologist, or multidisciplinary tumor board. Every experimental metric reported below originates strictly from verified local cohorts (`datasets/`) and frozen logs (`outputs/final_experiments/`).

---

## 1. Project Introduction

### What Is MammoSense?
**MammoSense** is an end-to-end research-backed Clinical Decision Support System (CDSS) SaaS platform for breast cancer diagnosis, tumor staging (`T1` vs `T2+`), and survival risk stratification across **seven breast oncology modalities**:
1. Mammography (`CBIS-DDSM`)
2. Breast Ultrasound (`Dataset_BUSI_with_GT`)
3. Histopathology (`IDC` & `TCGA SVS`)
4. Breast MRI (`TCGA-BRCA`)
5. Clinical Biomarkers (`WBCD-30`)
6. Electronic Health Records (`BRCA-33` / `TCGA-30`)
7. Genomic Profiling (`GSE45827` unimodal isolated & `TCGA RNA_CNV-331` via train-only `PCA-16`)

### Why Does This Problem Matter?
Traditional multimodal medical AI pipelines make an unrealistic operational assumption: **that every patient arrives with all imaging scans, pathology slides, EHR panels, and genomic assays simultaneously.** In real-world hospitals and screening centers:
- Complementary imaging (such as contrast DCE-MRI) or multi-gene panels are frequently delayed, unavailable, or omitted.
- Standard concatenation networks break at inference time or feed naive zero vectors into dense fusion layers, silently distorting predictions and confidence estimates.
- Unpaired public benchmark cohorts are sometimes merged synthetically, creating dataset-origin leakage shortcuts rather than valid clinical signal.

### Main Innovation
MammoSense resolves these bottlenecks inside a single lightweight PyTorch fusion architecture integrated directly into a production SaaS platform:
- **Explicit 7-Bit Binary Modality Masking ($M_i$)** guaranteeing `0.00%` decision influence for missing inputs.
- **Stochastic Modality Dropout (`p = 0.25`)** during training to enforce graceful degradation across arbitrary subsets ($k = 1 \dots 4$).
- **Masked Adaptive Gated Attention** dynamically weighting provided modalities per patient.
- **Quantitative Explainable AI (XAI)** via Grad-CAM, Grad-CAM++, permutation SHAP, and attention faithfulness checks.
- **Lightweight CPU-Ready Deployment** (`85,638` core fusion parameters, `0.327 MB`, `1.579 ms` mean CPU inference latency) paired with validation-fit Temperature Scaling, 20-pass MC Dropout uncertainty estimation, 3-tier clinical triage, and downloadable 2-page PDF reports.

---

## 2. Research Contribution

### Missing Modality Resilience
Every patient sample carries a binary availability indicator mask $M_i \in \{0, 1\}^7$ alongside their active modality tensors. Before computing cross-modal attention weights, unavailable slots are masked to $-\infty$ prior to softmax normalization (`masked_fill(~active_mask, float('-inf'))`), mathematically guaranteeing:
$$w_k = 0.0 \quad \text{whenever modality } k \text{ is absent}, \qquad \sum_{k : M_{i,k}=1} w_k = 1.0$$
Combined with **Stochastic Modality Dropout** during training (randomly dropping active subsets while enforcing $\ge 1$ active modality per patient), `Unified7ModalityFusionNet` avoids zero-padding bias and degrades gracefully when pathology slides, MRI volumes, EHR forms, or genomic arrays are omitted at inference time.

### Adaptive Gated Attention
Instead of fixed summation or naive concatenation, active modality embeddings are projected into a shared regularized latent space ($\text{LayerNorm} \to \mathbb{R}^{128}$ + learnable modality identity embedding) and fused via gated attention:
$$e_k = v^\top \tanh(W_g z_k + b_g), \qquad z_{\text{fused}} = \sum_{k=1}^{7} w_k z_k$$
To prevent cross-cohort dataset-origin shortcuts between benign/malignant screening datasets and 100%-malignant paired `TCGA-BRCA` cases, **three decoupled linear classification heads** sit atop $z_{\text{fused}}$: `head_diagnosis`, `head_t_stage`, and `head_survival`. High-dimensional `TCGA RNA_CNV-331` features are compressed via strictly fold-isolated `StandardScaler + PCA(n_components=16)` fitted on training folds only.

### Explainable AI
MammoSense delivers multi-level transparency verified against quantitative causal perturbation audits:
- **Spatial Imaging XAI:** Live `Grad-CAM` and `Grad-CAM++` heatmaps overlaid on uploaded Mammography, Ultrasound, Histopathology, and MRI scans.
- **Modality Attribution & Faithfulness:** Exact attention weight breakdown (`w_k`) rendered per patient alongside verified faithfulness results (`faithfulness_ablation.csv`): masking out the highest-weighted active modality ($w_{\max}$) shifts calibrated probability by **`0.3049 ± 0.2949`** (`36.07%` decision flips), whereas masking the lowest-weighted modality ($w_{\min}$) shifts probability by only **`0.0115 ± 0.0236`** (`0.82%` flips).
- **Tabular & Genomic Drivers:** Live coalition permutation `SHAP` feature attributions highlighting positive (risk-raising) and negative (risk-lowering) clinical/EHR/PCA-16 drivers.

### Lightweight AI
Unlike monolithic fusion pipelines that bundle high-dimensional transcriptomic networks into inference memory, MammoSense cleanly **detaches the 14.11M-parameter `GSE45827` (54,675-probe) unimodal expert** from multimodal fusion:
- **Unified Fusion Core (`final_proposed_7mod.pt`):** **`85,638`** trainable parameters (**`0.0856M`**, **`0.327 MB`** weights, **`0.4356 MFLOPs`**) executing in **`1.579 ms`** mean CPU latency (**`2.601 ms` p95**).
- **Detached Runtime Pipeline (Core + Active Extractors):** `742,864` total parameters (`0.7429M`) running smoothly on standard CPU hospital hardware without requiring dedicated GPU servers.

---

## 3. System Architecture

MammoSense separates verified PyTorch scientific models (`src/`), persistent multi-user SaaS APIs (`backend/app/`), and a code-split clinical frontend (`frontend/src/`):

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│                   React 19 + TypeScript + Vite Frontend                     │
│  Home (Demo) │ Login/Register │ Dashboard │ Patients │ Cases │ Analyze     │
│  Result Page │ Explainability │ 2-Page PDF │ Reports │ Research │ Arch     │
└───────────────────────────────┬─────────────────────────────────────────────┘
                                │ HTTPS/HTTP JSON + Bearer JWT + Security Headers
                                ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    FastAPI Modular Backend (backend/app/)                   │
│  api/routes/   -> system (/health), auth, patients, cases, reports,         │
│                   explainability, workspace/summary, presets, predict       │
│  auth/         -> PBKDF2-HMAC-SHA256 (310k iters), HS256 JWT, RBAC guards   │
│  database/     -> SQLite WAL + Foreign Keys (+ Postgres URL readiness)      │
│                   Tables: users, patients, clinical_cases, diagnostic_reports│
│  utils/        -> Extension, PIL header, byte caps (<=25MB / <=2MB), CSV/JSON│
│  services/     -> Cached CDSSInferenceService + 2-Page PDF Report Generator │
└───────────────────────────────┬─────────────────────────────────────────────┘
                                │ Live Thread-Safe PyTorch Runtime
                                ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│              Verified ML Core (src/ + outputs/final_experiments/)           │
│  Compact Vision CNNs (~0.15M) + Clinical/EHR/PCA-16 MLPs -> 128-D Tokens   │
│  Unified7ModalityFusionNet (M_i Masking + Masked Adaptive Gated Attention)  │
│  Val-Fit Temperature Scaling + 20-Pass MC Dropout + Grad-CAM / SHAP         │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Repository Structure
- `backend/`: Modular FastAPI SaaS API (`api/`, `auth/`, `core/`, `database/`, `models/`, `schemas/`, `services/`, `utils/`, `live_server_smoke.py`).
- `frontend/`: Code-split React + TypeScript + Vite UI (`components/`, `context/`, `hooks/`, `layouts/`, `pages/`, `services/`, `types/`, `utils/`).
- `src/`: Core PyTorch encoders, `Unified7ModalityFusionNet`, Temperature Scaling, Grad-CAM/Grad-CAM++/SHAP explainers, profiler, and zero-leakage data pipeline.
- `datasets/` & `outputs/splits/`: Immutable raw cohorts and patient-disjoint manifest splits.
- `outputs/final_experiments/`: Frozen trained checkpoints, confusion matrices, ROC/PR curves, missing-modality ablations, noise robustness curves, calibration summaries, faithfulness tables, and statistical tests.
- `docs/`: [API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md), [SYSTEM_ARCHITECTURE.md](docs/architecture/SYSTEM_ARCHITECTURE.md), [DEPLOYMENT_ARCHITECTURE.md](docs/deployment/DEPLOYMENT_ARCHITECTURE.md), and [FOLDER_STRUCTURE.md](docs/FOLDER_STRUCTURE.md).
- `tests/`: Automated Python test suite (`53` tests across ML core, splits, checkpoints, Auth, RBAC, DB persistence, inference, explainability, and PDF export).

---

## 4. Verified Datasets & Two-Track Evaluation Protocol

All `2,685` clean unique patients (`train=1,890 / val=404 / test=405`, `0` cross-split patient leakage, `118` corrupt/excluded scans logged) are indexed under collision-free namespaces (`CBIS_P_*`, `BUSI_*`, `HISTO_*`, `CLIN_*`, `GSE_*`, `TCGA-*`):

- **Track A — Independent Screening & Molecular Benchmarks (`k = 1`):** `CBIS-DDSM` Mammography (`561` patients), `BUSI` Ultrasound (`780` patients), `IDC` Histopathology (`229` patients), `WBCD` Clinical (`569` patients), `GSE45827` Microarray (`137` patients), and `BRCA` EHR Survival (`334` patients).
- **Track B — Paired Multimodal `TCGA-BRCA` Staging (`N = 122`, `k = 2..4`, 5-Fold Stratified Patient CV):** Genuine paired patients across Histopathology SVS (`115/122`), Breast MRI (`122/122`), `RNA_CNV-331 -> PCA-16` (`122/122`), and EHR (`47/122`) predicting Pathologic T-Stage (`T1` vs `T2+`) across fold sizes `26 / 25 / 24 / 24 / 23`.

---

## 5. Verified Research Benchmarks (`outputs/final_experiments/`)

### Unimodal Experts & Paired Fusion Comparison

| Track / Model | Protocol (`n`) | Accuracy | F1-Score | ROC-AUC (or Mean ± SD) | PR-AUC | Params (`MB`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Clinical WBCD` | Patient Test (`85`) | `0.9412` | `0.9254` | `0.9882` | `0.9872` | `43,490` (`0.166`) |
| `Genomic GSE45827` (Isolated) | Patient Test (`22`) | `0.8636` | `0.9231` | `1.0000` | `1.0000` | `14,114,568` (`53.843`) |
| `Histopathology IDC` | Patient Test (`544`) | `0.8070` | `0.8094` | `0.8838` | `0.8799` | `153,650` (`0.586`) |
| `BUSI Ultrasound` | Patient Test (`116`) | `0.7845` | `0.5283` | `0.7689` | `0.5093` | `153,362` (`0.585`) |
| `EHR BRCA (Survival)` | Patient Test (`48`) | `0.7500` | `0.5000` | `0.6125` | `0.2950` | `63,618` (`0.243`) |
| `CBIS-DDSM Mammography` | Patient Test (`135`) | `0.5852` | `0.2000` | `0.5700` | `0.5491` | `153,362` (`0.585`) |
| `TCGA EHR-33 (T-Stage)` | 5-Fold CV (`47`) | `0.7021` | `0.7407` | `0.7331` (`0.7194±0.1719`) | `0.7516` | `23,170` (`0.088`) |
| `TCGA MRI (T-Stage)` | 5-Fold CV (`122`) | `0.6557` | `0.7000` | `0.6522` (`0.6361±0.1017`) | `0.7347` | `8,514` (`0.032`) |
| `Exp 2: ConcatFusionNet (pca_16)` | 5-Fold CV (`122`) | `0.5082` | `0.5833` | `0.4461` (`0.5007±0.1731`) | `0.5619` | `157,442` (`0.601`) |
| `Exp 3: LateFusionEnsemble (pca_16)` | 5-Fold CV (`122`) | `0.4836` | `0.5655` | `0.5031` (`0.5235±0.1091`) | `0.5872` | `93,454` (`0.356`) |
| **`Exp 4: Proposed Unified 7-Mod (pca_16)`** | **5-Fold CV (`122`)** | **`0.5656`** | **`0.6443`** | **`0.5286` (`0.5701±0.1027`)** | **`0.6426`** | **`85,638` (`0.327`)** |

- **Unified Multi-Task Verification (`final_proposed_7mod.pt`):** `Head A (diagnosis)` test (`n=342`): **`ROC-AUC = 0.8822`**, `PR-AUC = 0.8873`; `Head B (t_stage)` CV (`n=122`): `0.5701 ± 0.1027`; `Head C (survival)` test (`n=48`): `0.5798`.
- **Calibration & Triage (`calibration_uncertainty_summary.csv`):** Temperature Scaling cuts ECE `0.3408 -> 0.1250`, Brier `0.3723 -> 0.2615`, NLL `1.3665 -> 0.7203`; 3-tier clinical triage splits `21.31%` AutoReport, `31.97%` StandardReview, `46.72%` EscalateUncertain.
- **Missing-Modality AUC Retention (`missing_modality_ablations.csv`):** Retains **`99.68%`** (`drop_histopathology`), **`98.21%`** (`drop_ehr`), **`112.51%`** (`mri_only`), **`113.08%`** (`svs_plus_mri`), and **`117.24%`** (`drop_rna_cnv`, `0.6197` AUC).
- **Honest Limitations:** Multi-modality overlap is bounded to `N = 122` paired TCGA-BRCA cases (`k = 2..4`), yielding underpowered DeLong differences (`p = 0.0958` vs Concat, `p = 0.5476` vs LateFusion) and noisy `RNA_CNV` variance mitigated via fold-isolated `PCA-16`.

---

## 6. SaaS Clinical Workflow & Demo Mode

1. **Public Overview & Demo Preview (`/`):** Shows a live held-out `TCGA-BRCA` evaluation preset explicitly marked **`EVALUATION DEMO DATA`**, never mixed with real workspace records.
2. **Operator Authentication (`/register`, `/login`):** Role-scoped JWT sessions (`doctor`, `researcher`, `admin`) backed by salted PBKDF2-HMAC-SHA256 (`310,000` iterations).
3. **Clinical Dashboard (`/workspace`):** Live `today_*` & total counts, API/Database health, prediction/triage breakdown, recent patients/cases/reports, and verified research highlights.
4. **Patient & Case Management (`/patients`, `/cases`):** Create unique de-identified patients, manage staging/screening cases (`created -> analyzed -> reviewed -> archived`), search, filter, and paginate.
5. **Structured Modality Analysis (`/analyze`):** 5-step visual workflow stepper with extension/byte-limit/CSV/JSON validation and optional `DEMO DATA` evaluation presets (`tcga_complete`, `tcga_missing`, `screening_multimodal`).
6. **Clinical Result, Deep Explainability & 2-Page PDF (`/results/:reportId`, `/explainability/:reportId`, `/reports`):** View calibrated probabilities, `✓ Available` vs `⚠ Missing (0.00%)` modality panels, MC Dropout uncertainty gauges, `Grad-CAM` / `Grad-CAM++`, directional `SHAP` drivers, and download a privacy-safe **2-page A4 Clinical PDF Report** (raw scans are never persisted in SQLite or PDFs).

---

## 7. Installation, Environment Setup & Quick Start

### Prerequisites
- Python `>= 3.10` (`D:\Users\singh\anaconda3\python.exe` or local virtual environment)
- Node.js `>= 18` & `npm`

### 1. Environment Configuration (Optional Overrides)
```bash
cp backend/.env.example backend/.env         # Override MAMMOSENSE_JWT_SECRET before production!
cp frontend/.env.example frontend/.env.local
```

### 2. Start Backend & Frontend (Two Terminals)
```powershell
# Terminal 1 — FastAPI Backend (from repository root)
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

```powershell
# Terminal 2 — React + TypeScript Frontend
cd frontend
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```
Open **`http://127.0.0.1:5173`** in your browser and inspect OpenAPI docs at **`http://127.0.0.1:8000/docs`**.

### 3. Cloud Deployment (Render Backend + Vercel Frontend)
- **Backend (Render):** Blueprint ready via [render.yaml](render.yaml) (`uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT`, CPU PyTorch wheel optimization, `$PORT` support, `MAMMOSENSE_JWT_SECRET`, Vercel CORS origins/regex, and cloud preprocessor fallback in `backend/artifacts/` so Render boots cleanly without `datasets/`).
- **Frontend (Vercel):** Set Vercel Root Directory to `frontend`, configure `VITE_API_BASE_URL=https://<your-render-service>.onrender.com` & `VITE_API_TIMEOUT_MS=90000`, and deploy using [frontend/vercel.json](frontend/vercel.json) SPA rewrites and security headers.
- **Storage Guide:** See [docs/deployment/DATABASE_DEPLOYMENT.md](docs/deployment/DATABASE_DEPLOYMENT.md) and [docs/deployment/DEPLOYMENT_ARCHITECTURE.md](docs/deployment/DEPLOYMENT_ARCHITECTURE.md) for Render Persistent Disk SQLite setup and PostgreSQL migration.

---

## 8. Testing, Security & Verification

```bash
# Run full 53-test backend SaaS + ML verification suite
python -m unittest discover -s tests -v

# Verify live Uvicorn startup & HTTP endpoints from root & backend/
python -m backend.live_server_smoke

# Run TypeScript type check & code-split Vite production build
cd frontend && npm run build
```

See [docs/API_DOCUMENTATION.md](docs/API_DOCUMENTATION.md) for endpoint contracts and [docs/deployment/DEPLOYMENT_ARCHITECTURE.md](docs/deployment/DEPLOYMENT_ARCHITECTURE.md) for production deployment guidance.
