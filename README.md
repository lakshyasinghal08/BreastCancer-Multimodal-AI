<div align="center">

<br />

# MammoSense

### Missing-Modality-Resilient, Lightweight & Explainable Multimodal Breast Cancer Clinical Decision Support System

<p>
  <strong>7-Modality Masked Adaptive Gated Attention Fusion</strong> &bull;
  <strong>Grad-CAM / Grad-CAM++ &amp; Permutation SHAP</strong> &bull;
  <strong>Temperature-Scaled Triage, Sample Demo &amp; Enterprise Cloud SaaS</strong>
</p>

[![Python 3.11.11](https://img.shields.io/badge/Python-3.11.11-0f172a?style=for-the-badge&logo=python&logoColor=white)](#technology-stack)
[![PyTorch](https://img.shields.io/badge/PyTorch-85%2C638%20Fusion%20Params-1e3a8a?style=for-the-badge&logo=pytorch&logoColor=white)](#model-performance)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI%20%2B%20SQLite-059669?style=for-the-badge&logo=fastapi&logoColor=white)](#api-documentation)
[![React 19 + TypeScript](https://img.shields.io/badge/Frontend-React%2019%20%2B%20Vite-0284c7?style=for-the-badge&logo=react&logoColor=white)](#technology-stack)
[![Render + Vercel](https://img.shields.io/badge/Deployment-Render%20%2B%20Vercel-4338ca?style=for-the-badge&logo=vercel&logoColor=white)](#deployment)
[![License: MIT](https://img.shields.io/badge/License-MIT-334155?style=for-the-badge)](#license-and-citation)

<br />

[Overview](#project-overview) &bull;
[Features](#key-features) &bull;
[Architecture](#architecture) &bull;
[Datasets](#dataset-information) &bull;
[Performance](#model-performance) &bull;
[SaaS Platform](#saas-features) &bull;
[Local Setup](#local-setup) &bull;
[Deployment](#deployment) &bull;
[API Docs](#api-documentation)

</div>

---

> **Clinical Safety Disclaimer:** MammoSense is a research **Clinical Decision Support System (CDSS)** and is **not** approved for standalone clinical diagnosis. Every model score, uncertainty measure, triage tier, and visual explanation must be reviewed by a certified radiologist, pathologist, or multidisciplinary oncology team. All built-in sample cases (`Patient A`–`Patient G`) are strictly labeled **`Synthetic Demo Data - Not For Clinical Use`**. All experimental figures originate strictly from verified local cohorts (`datasets/`) and frozen logs (`outputs/final_experiments/`).

---

## Project Overview

### Problem
Oncology clinics rarely collect every breast cancer diagnostic modality simultaneously. A screening visit may produce ultrasound images and fine-needle aspirate (FNA) biomarkers without contrast MRI or RNA copy-number sequencing, while late diagnostic cases may carry histopathology slides and EHR panels without mammograms. Conventional concatenation-based multimodal networks crash when modalities are absent, rely on zero-padded vectors that bias logits, or bundle oversized genomic encoders (`14M+` parameters) that cannot deploy cleanly on CPU servers.

### Motivation
We built **MammoSense** to bridge reproducible multimodal breast cancer AI research with a real clinical SaaS workflow—handling arbitrary missing modalities (`1` to `7` inputs), quantifying epistemic uncertainty before making high-risk assertions, and explaining every decision visually and quantitatively without exposing Protected Health Information (PHI).

### Solution
MammoSense combines detached lightweight unimodal extractors (`4` compact CNNs + Clinical/EHR/PCA-16 Residual MLPs), **Stochastic Modality Dropout**, and **Masked Adaptive Gated Attention** (`Unified7ModalityFusionNet`, **`85,638` parameters**, **`1.579 ms`** mean CPU latency) inside a production **FastAPI + React 19 / TypeScript** SaaS web application deployable on Render and Vercel.

---

## Key Features

- **Multimodal AI & 7-Modality Fusion:** Unites Mammography (`CBIS-DDSM`), Ultrasound (`BUSI`), Histopathology (`IDC` / `TCGA SVS`), Breast MRI (`TCGA`), Clinical Biomarkers (`WBCD-30`), Electronic Health Records (`BRCA-33` / `TCGA-30`), and Genomics (`TCGA RNA_CNV-331` via fold-isolated `PCA-16`, keeping `GSE45827` isolated).
- **Missing-Modality Handling (`M_i` Gate):** Applies a binary availability mask setting unavailable modalities to `-inf` prior to softmax, guaranteeing exact weight `w_k = 0.0` when a modality is absent (`max_weight_when_absent == 0.0`).
- **Explainable AI (Grad-CAM & SHAP):** Generates live `Grad-CAM` and `Grad-CAM++` localization overlays for imaging exams, permutation `SHAP` feature attributions for tabular panels, and adaptive modality weight charts separated cleanly into **For Clinicians** and **For Researchers** perspectives.
- **Calibration & Clinical Triage:** Applies post-hoc `TemperatureScaler` calibration and 20-pass Monte Carlo Dropout to stratify predictions into **Tier 1 Auto-Report**, **Tier 2 Standard Review**, and **Tier 3 Escalate Uncertain**.
- **Clinical Reporting & PDF Export:** Renders privacy-safe, two-page A4 PDF clinical reports in memory without storing raw patient scans on disk.
- **Enterprise SaaS & Zero-Auth Sample Library:** Supports full authenticated patient/case workflows plus a public 7-patient Sample Dataset Library (`Patient A`–`Patient G`) so reviewers can evaluate live PyTorch inference immediately.

---

## Architecture

### High-Level Cloud & System Architecture

```mermaid
flowchart LR
    U["Clinician / Reviewer Browser"] --> V["Vercel Edge CDN<br/>React 19 · TypeScript · Vite"]
    V -->|"HTTPS REST + Bearer JWT + GZip"| R["Render FastAPI Backend<br/>Startup Preflight · Rate Limiter · Auth/RBAC · PDF"]
    R -->|"Uploaded Exams or 7 Demo Presets"| E["Detached Encoders<br/>4 CNNs (~0.15M) + Clinical/EHR/PCA-16 MLPs"]
    E -->|"128-D Tokens + 7-Bit Mask Mᵢ"| F["Unified7ModalityFusionNet<br/>Masked Adaptive Gated Attention (85,638 params)"]
    F --> H["Decoupled Linear Heads<br/>Diagnosis · T-Stage · Survival"]
    R <--> DB[("SQLite WAL / PostgreSQL Ready<br/>Users · Patients · Cases · Reports · Revoked Tokens")]
```

### Backend Architecture (`backend/`)
- **Entry & Security (`app/main.py`, `app/core/`):** Centralized `BackendSettings`, pre-flight `run_startup_validation()`, writable `MPLCONFIGDIR`/`TORCH_HOME` ephemeral setup, `GZipMiddleware`, sliding-window rate limiter (`429 RATE_LIMIT_EXCEEDED`), CORS rules, HTTPS HSTS, and `X-Request-ID` tracing.
- **Auth & Persistence (`app/auth/`, `app/database/`):** PBKDF2-HMAC-SHA256 password hashing (310,000 iterations), HS256 JWT with `jti` claim backed by `revoked_tokens` server-side invalidation on `/auth/logout`, SQLite WAL schema with additive migrations, and documented PostgreSQL migration path.
- **Inference & Cloud Artifacts (`app/services/`, `backend/artifacts/`):** Singleton `CDSSInferenceService` loaded in resilient mode (degrades gracefully to `503 MODEL_UNAVAILABLE` if checkpoints are missing rather than crashing Uvicorn), seamlessly falling back to non-PHI pre-fitted runtime scalers in `backend/artifacts/` when `datasets/` is absent on Render.

### Frontend Architecture (`frontend/`)
- **Design System (`src/components/ui/`):** Reusable enterprise SaaS primitives (`SaasCard`, `MetricCard`, `StatusBadge`, `SectionHeader`, `InfoTooltip`, `ModalDialog`, `ConfirmDialog`, `WorkflowTimeline`, `DataVizCard`, `EmptyState`, `ErrorState`, `LoadingSkeleton`).
- **Route Code Splitting (`src/App.tsx`, `vite.config.ts`):** Lazy-loaded pages across `/` (Landing), `/workspace` (Operations Dashboard), `/patients`, `/cases`, `/analyze` (5-step guided Upload + 7-patient Sample Demo), `/results/:id`, `/explainability/:id` (`For Clinicians` / `For Researchers`), `/reports`, `/research`, `/architecture`, `/system-status`, and `/profile`.

### ML Pipeline (`src/`)
1. **Preprocessing (`src/preprocessing/`):** PIL validation, aspect-preserving letterboxing, train-only Z-score normalization, and fold-isolated `PCA(16)` for `TCGA RNA_CNV-331`.
2. **Feature Extraction (`src/models/`):** Detached CNNs and Residual MLPs outputting `128`-D modality embeddings.
3. **Fusion Core (`src/models/fusion/`):** Shared latent projection + `25%` Stochastic Modality Dropout + `MaskedAdaptiveGatedAttention` + decoupled linear task heads (`diagnosis`, `t_stage`, `survival`).
4. **Calibration & XAI (`src/calibration/`, `src/explainability/`):** `TemperatureScaler`, 20-pass MC Dropout, `GradCAM` / `GradCAMPlusPlus`, and `compute_permutation_shap`.

---

## Technology Stack

- **Frontend:** React `19`, TypeScript, React Router, Vite (`manualChunks` splitting), Custom Clinical CSS Design System
- **Backend:** FastAPI, Uvicorn (`--proxy-headers`), Python `3.11.11`, Pydantic v2, PyJWT, SQLite WAL
- **AI & Scientific Compute:** PyTorch (`>=2.1`), Multimodal Masked Attention Fusion, Grad-CAM / Grad-CAM++, Permutation SHAP, NumPy, Pandas, SciPy, PyArrow, Matplotlib, Pillow

---

## Dataset Information

- **Verified Clean Patients:** `2,685` de-identified patients partitioned patient-disjointly into **`1,890` train / `404` validation / `405` test** with **`0` cross-split leakage** ([`outputs/final_experiments/phase1_audit_report.json`](outputs/final_experiments/phase1_audit_report.json)).
- **Patient-Level Namespacing:** Collision-free prefixes (`CBIS_P_*`, `BUSI_*`, `HISTO_*`, `CLIN_*`, `GSE_*`, `TCGA-*`) prevent numeric ID collisions (such as raw ID `8913` between WBCD and IDC).
- **Real Cohort Breakdown ([`outputs/final_experiments/phase1_manifest_summary.csv`](outputs/final_experiments/phase1_manifest_summary.csv)):**
  - `CBIS-DDSM` Mammography (`561` patients, `881` clean images)
  - `BUSI` Ultrasound (`780` patients, `780` images)
  - `IDC` + `TCGA SVS` Histopathology (`344` patients, `301,627` tiles)
  - `TCGA-BRCA` MRI (`122` patients, `173,487` slices)
  - `WBCD` Clinical (`569` patients, `30` features)
  - `BRCA` / `TCGA` EHR (`334` patients, `47` paired with TCGA-BRCA)
  - `GSE45827` + `TCGA RNA_CNV-331` Genomic (`259` patients; `122` paired `RNA_CNV-331` via `PCA-16`)
- **Zero Sensitive Data Uploads:** `datasets/`, raw clinical images, and local `.db` databases are excluded via [`.gitignore`](.gitignore). The application never persists uploaded raw scans to disk or database tables.

---

## Model Performance

All metrics below are directly read from [`outputs/final_experiments/master_results_table.csv`](outputs/final_experiments/master_results_table.csv) and [`outputs/final_experiments/evaluation/`](outputs/final_experiments/evaluation):

### Paired `TCGA-BRCA` 5-Fold Patient-Disjoint CV (`n = 122`, T1 vs T2+, Fold-Isolated PCA-16)

| Model | Params | Size (MB) | CPU Latency (ms) | CV ROC-AUC (Mean±SD) | CV F1 (Mean±SD) | OOF ROC-AUC | Temp-Scaled ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ConcatFusionNet (Zero-Pad)** | 157,442 | 0.601 | 1.242 | 0.5007 ± 0.1731 | 0.5803 ± 0.1607 | 0.4461 | 0.1734 |
| **LateFusionEnsemble** | 93,454 | 0.356 | 2.534 | 0.5235 ± 0.1091 | 0.5608 ± 0.1190 | 0.5031 | 0.1209 |
| **MammoSense Proposed (Masked Attn + Dropout)** | **85,638** | **0.327** | **1.579** | **0.5701 ± 0.1027** | **0.6454 ± 0.0863** | **0.5286** | **0.1250** |

### Verified Calibration, Missing-Modality & Faithfulness Benchmarks
- **Strict Absent Masking:** `max_weight_when_absent = 0.0` across all absent EHR (`n = 75`) and Histopathology (`n = 7`) cases.
- **Calibration Gain:** Post-hoc Temperature Scaling reduced ECE from `0.3408` to `0.1250` (`-63%`) and Brier Score from `0.3723` to `0.2615`.
- **Quantitative XAI Faithfulness:** Masking the top-weighted active modality (`w_max`) alters predicted probability by `0.3049` (`36.07%` decision flips) versus `0.0115` (`0.82%` flips) when masking `w_min`.
- **Clinical Triage Breakdown (`n = 122`):** Tier 1 Auto-Report (`21.31%`), Tier 2 Standard Review (`31.97%`), Tier 3 Escalate Uncertain (`46.72%`).

### Limitations
1. **Paired Cohort Size (`N = 122`):** Overlapping real multimodal records (`k = 2..4`) exist only in TCGA-BRCA, limiting statistical power on subgroup DeLong tests.
2. **Noise Sensitivity on Unimodal BUSI (`n = 116`):** Clean ultrasound achieves `0.7689` ROC-AUC, but severe Gaussian, Salt & Pepper, and Speckle corruptions lower sensitivity and trigger clinician escalation.
3. **Research Scope:** Not cleared by FDA/CE for autonomous clinical diagnosis; intended purely for decision support and academic validation.

---

## SaaS Features

- **Authentication & RBAC:** Register/login (`doctor`, `researcher`, `admin`) with salted PBKDF2 hashing and server-side JWT revocation on sign-out.
- **Patient Management:** Create, search, inspect, and manage de-identified patient identifiers scoped per user/admin (`PatientsPage`).
- **Case & Longitudinal Workflow:** Track cases (`created` → `analyzed` → `reviewed`), link scans/CSVs, re-run analysis as new exams arrive, and view unified chronological activity timelines (`WorkspacePage`, `CasesPage`).
- **Reports & PDF Export:** Browse searchable/filterable report history (`ReportsPage`), inspect **For Clinicians** / **For Researchers** Explainability (`ExplainabilityPage`), and download 2-page PDF clinical reports (`GET /reports/{id}/pdf` and `POST /demo/report/pdf`).

---

## Local Setup

### Backend
1. **Install dependencies** (Python `3.11+` recommended):
   ```bash
   git clone https://github.com/lakshyasinghal08/BreastCancer-Multimodal-AI.git
   cd BreastCancer-Multimodal-AI

   python -m pip install --upgrade pip
   pip install --index-url https://download.pytorch.org/whl/cpu torch
   pip install -r backend/requirements.txt
   pip install --no-deps --no-build-isolation -e .
   ```
2. **Environment variables:** Copy [`backend/.env.example`](backend/.env.example) to `backend/.env` and customize `MAMMOSENSE_JWT_SECRET`, `MAMMOSENSE_CORS_ORIGINS`, and `MAMMOSENSE_DATABASE_URL` as needed.
3. **Run FastAPI server:**
   ```bash
   # From repository root:
   uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
   # OR inside backend/:
   cd backend && uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
   ```

### Frontend
1. **Install packages:**
   ```bash
   cd frontend
   npm ci
   ```
2. **Environment variables:** Copy [`frontend/.env.example`](frontend/.env.example) to `frontend/.env.local` (`VITE_API_BASE_URL=http://127.0.0.1:8000`).
3. **Run Vite dev server:**
   ```bash
   npm run dev
   ```

---

## Deployment

### Render Backend (`render.yaml`)
- Connect GitHub repo via **Render → Blueprints** (keep Root Directory at `.`).
- **Build Command:** CPU PyTorch + `backend/requirements.txt` + `pip install --no-deps --no-build-isolation -e .`
- **Start Command:**
  ```bash
  uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT --proxy-headers --forwarded-allow-ips="*"
  ```
- **Required Render Env Vars:** `MAMMOSENSE_ENV=production`, `MAMMOSENSE_DEVICE=cpu`, `MAMMOSENSE_JWT_SECRET` (auto-generated 32+ chars), `MAMMOSENSE_CORS_ORIGINS` (`https://<your-vercel-app>.vercel.app`), `MAMMOSENSE_CORS_ORIGIN_REGEX` (`^https://.*\.vercel\.app$`), `MAMMOSENSE_DATABASE_URL` (`sqlite:////var/data/mammosense.db` with Persistent Disk or PostgreSQL).

### Vercel Frontend (`frontend/vercel.json`)
- Connect `frontend` Root Directory in Vercel with Framework Preset `Vite`, build `npm run build`, output `dist`.
- **Required Vercel Env Vars:** `VITE_API_BASE_URL=https://<your-render-service>.onrender.com`, `VITE_API_TIMEOUT_MS=90000`.
- Full troubleshooting and PostgreSQL migration details live in [`docs/deployment/DEPLOYMENT_ARCHITECTURE.md`](docs/deployment/DEPLOYMENT_ARCHITECTURE.md) and [`docs/deployment/DATABASE_DEPLOYMENT.md`](docs/deployment/DATABASE_DEPLOYMENT.md).

---

## API Documentation

Interactive OpenAPI docs are available at `/docs` and `/openapi.json`:

| Endpoint Group | Routes | Auth | Notes |
| :--- | :--- | :---: | :--- |
| **System & Health** | `GET /health`, `GET /system/status` | Public | Model health, CPU params, DB status, memory telemetry |
| **Authentication** | `POST /auth/register`, `POST /auth/login`, `POST /auth/logout`, `GET /auth/me` | Public / Bearer | HS256 JWT + SQLite `revoked_tokens` invalidation |
| **Patients** | `POST /patients`, `GET /patients`, `GET/DELETE /patients/{id}` | Bearer | Owner/admin scoped patient registry |
| **Cases & Dashboard** | `POST /cases`, `GET /cases`, `GET/PATCH/DELETE /cases/{id}`, `GET /workspace/summary` | Bearer | Case lifecycle & aggregated KPIs |
| **Reports & PDF** | `GET /reports`, `GET /reports/{id}`, `GET /reports/{id}/pdf`, `GET /explainability/{id}` | Bearer | Stored reasoning summaries & 2-page PDF reports |
| **Live AI Inference** | `POST /predict` | Optional | Accepts 1–7 uploaded modalities; saves report if `case_id` passed |
| **Sample Demo** | `GET /demo/cases`, `GET /demo/cases/{id}`, `POST /demo/report/pdf` | Public | 7 synthetic sample patients (`Not For Clinical Use`) |
| **Research & Models** | `GET /models`, `GET /benchmarks`, `GET /presets/{id}` | Public | Verified checkpoint list & frozen evaluation CSVs |

---

## Screenshots

Verified experimental plots are included under [`outputs/final_experiments/evaluation/`](outputs/final_experiments/evaluation), and live application screenshots can be added to a `docs/screenshots/` folder:

```markdown
<!-- Suggested UI Screenshot Slots for Public Portfolio -->
docs/screenshots/
├── 01-landing-hero.png          # Landing Page + Live Held-Out Preview Frame
├── 02-workspace-dashboard.png   # Clinical Operations Dashboard & Timeline
├── 03-guided-analysis.png       # 5-Step Guided Intake + 7-Patient Demo Library
├── 04-clinical-result-xai.png   # Clinical Summary + Grad-CAM++ + SHAP Drivers
└── 05-research-benchmarks.png   # Missing-Modality Retention & Calibration Charts
```

Included verified scientific figures in repository:
- [`missing_modality_retention.png`](outputs/final_experiments/evaluation/missing_modality_retention.png)
- [`reliability_diagram.png`](outputs/final_experiments/evaluation/reliability_diagram.png)
- [`modality_attention_weights.png`](outputs/final_experiments/evaluation/xai/modality_attention_weights.png)
- [`busi_ultrasound_noise.png`](outputs/final_experiments/evaluation/busi_ultrasound_noise.png)

---

## Future Roadmap

- Multi-institutional prospective federated trials (`N > 500` paired patients with ≥ 4 overlapping modalities).
- Managed PostgreSQL connection pooling and encrypted S3/R2 audit-snapshot archival.
- Ultrasound speckle/adversarial noise augmentation training and DICOM PACS / HL7 FHIR integration.

---

## Research Contribution

MammoSense demonstrates an end-to-end, reproducible methodology for **resource-constrained, incomplete-data medical AI**: decoupling unpaired cohorts to eliminate dataset-origin shortcuts, pruning heavyweight microarray encoders during multimodal fusion (`14.11M` → `0.0856M` params), enforcing mathematically zero attention weight for absent exams (`M_i`), verifying attention faithfulness quantitatively (`w_max` vs `w_min` ablation), and shipping the verified system as an explainable clinical SaaS platform.

---

## License and Citation

- **License:** Released under the [MIT License](LICENSE).
- **Citation:** See [`CITATION.cff`](CITATION.cff) or cite:

```bibtex
@article{mammosense2026,
  title   = {Multimodal Deep Learning for Breast Cancer Diagnosis, Staging, and Risk Stratification Across Seven Clinical Modalities},
  author  = {Multimodal Breast Cancer AI Collaborative Research Consortium},
  year    = {2026},
  note    = {MammoSense Clinical Decision Support System Framework}
}
```
