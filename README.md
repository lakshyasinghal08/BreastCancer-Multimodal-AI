<div align="center">

<br />

# MammoSense

### Missing-Modality-Resilient, Lightweight & Explainable Multimodal Breast Cancer Clinical Decision Support System

<p>
  <strong>Unified 7-Modality Masked Adaptive Gated Attention Fusion</strong> &bull;
  <strong>Grad-CAM / Grad-CAM++ &amp; Permutation SHAP</strong> &bull;
  <strong>Temperature-Scaled Uncertainty Triage &amp; Cloud SaaS</strong>
</p>

[![Python 3.11](https://img.shields.io/badge/Python-3.11.11-0f172a?style=for-the-badge&logo=python&logoColor=white)](#-installation)
[![PyTorch](https://img.shields.io/badge/PyTorch-85%2C638%20Fusion%20Params-1e3a8a?style=for-the-badge&logo=pytorch&logoColor=white)](#-research-results)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI%20%2B%20SQLite-059669?style=for-the-badge&logo=fastapi&logoColor=white)](#-api-documentation)
[![React 19 + TypeScript](https://img.shields.io/badge/Frontend-React%2019%20%2B%20Vite-0284c7?style=for-the-badge&logo=react&logoColor=white)](#-technology-stack)
[![Render + Vercel](https://img.shields.io/badge/Deployment-Render%20%2B%20Vercel%20%2B%20Docker-4338ca?style=for-the-badge&logo=vercel&logoColor=white)](#-deployment)
[![License: MIT](https://img.shields.io/badge/License-MIT-334155?style=for-the-badge)](LICENSE)

<br />

[Overview](#overview) &bull;
[Innovation](#innovation) &bull;
[Architecture](#architecture) &bull;
[AI Pipeline](#ai-pipeline) &bull;
[Demo Mode](#demo-mode) &bull;
[Deployment](#deployment) &bull;
[API Docs](#api-documentation) &bull;
[Research Results](#research-results)

</div>

---

> **Clinical Safety Notice:** MammoSense is a research **Clinical Decision Support System (CDSS)** platform and is **not** cleared for standalone clinical diagnosis. Every model output, uncertainty metric, triage tier, and explanation must be reviewed by a certified clinician. All built-in demo cases (`Patient A`–`Patient G`) are strictly flagged **`Synthetic Demo Data - Not For Clinical Use`** and isolated from database records. Every research metric below originates solely from verified local cohorts (`datasets/`) and frozen outputs (`outputs/final_experiments/`).

---

## Overview

**MammoSense** combines reproducible multimodal oncology AI research with a production-ready **FastAPI + React/TypeScript** clinical SaaS platform. Designed for real-world hospital workflows where patients rarely arrive with all seven diagnostic workups completed simultaneously, MammoSense accepts **any subset of 1 to 7 breast cancer modalities** and produces calibrated predictions, 20-pass Monte Carlo Dropout uncertainty estimates, clinical triage recommendations, visual/feature explainability, and downloadable two-page PDF clinical reports.

Supported modalities:
1. **Mammography** (`CBIS-DDSM`)
2. **Ultrasound** (`BUSI`)
3. **Histopathology** (`IDC` patches & `TCGA` whole-slide tiles)
4. **Breast MRI** (`TCGA-BRCA` DCE-MRI slices)
5. **Clinical Biomarkers** (`WBCD` 30-feature FNA cytomorphometry)
6. **Electronic Health Records** (`BRCA-33` / `TCGA-30`)
7. **Genomic Profiling** (`TCGA RNA_CNV-331` compressed via fold-isolated `PCA-16`, with `GSE45827` 54,675-probe microarray isolated as a standalone unimodal benchmark)

---

## Research Problem

Multimodal clinical AI models commonly fail in practical oncology workflows for four reasons:
1. **Incomplete Patient Intake:** Conventional concatenation networks expect fixed-size vectors for every modality, failing when imaging or sequencing is missing or distorting logits via naive zero-padding.
2. **Cross-Cohort Pairing Leakage:** Pairing unrelated single-modality cohorts artificially inflates benchmark scores through dataset-origin shortcuts rather than biological synergy.
3. **Overweight Microarray Encoders:** High-dimensional genomic towers (e.g., `54,675`-probe `GSE45827` at `14.11M` params / `53.84 MB`) bloat fusion deployment footprints when left coupled inside runtime graphs.
4. **Opaque Uncalibrated Outputs:** Raw softmax scores without temperature scaling or epistemic uncertainty hide borderline high-risk cases that require clinician escalation.

---

## Innovation

MammoSense addresses all four gaps inside one unified, leak-free framework:

- **Zero-Crash Modality Masking ($M_i \in \{0,1\}^7$):** Unavailable modalities are masked with `-inf` prior to softmax in `MaskedAdaptiveGatedAttention`, mathematically guaranteeing `max_weight_when_absent == 0.0` so absent modalities exert strictly zero influence.
- **Stochastic Modality Dropout:** During 5-fold training, random active modality subsets are dropped while keeping $\ge 1$ modality active per patient, teaching graceful single-modality and multi-missing fallback.
- **Decoupled Task Heads & Cohort Integrity:** Unpaired screening benchmarks (`2,563` single-modality patients) are kept isolated from paired `TCGA-BRCA` (`N = 122`, $k \in [2, 4]$ modalities) via dedicated linear heads (`head_diagnosis`, `head_t_stage`, `head_survival`), plus namespaced patient IDs preventing raw numeric ID collision (`8913`).
- **Lightweight Detached Footprint:** Detaching `GSE45827` and compressing `TCGA RNA_CNV-331` via fold-isolated `PCA(16)` yields a core fusion module with **`85,638` parameters (`0.327 MB`)** running in **`1.579 ms` mean CPU latency**.
- **Faithful Multi-Level XAI & 3-Tier Triage:** Combines `Grad-CAM` / `Grad-CAM++`, permutation `SHAP`, modality attention weights verified by ablation faithfulness (`|ΔP| = 0.305` on `w_max` vs `0.011` on `w_min`), Temperature Scaling calibration, and MC Dropout (`T = 20`) 3-tier clinical triage.

---

## Architecture

```mermaid
flowchart LR
    UI["Vercel Frontend<br/>React 19 + TypeScript + Vite SPA"] -->|HTTPS REST + Bearer JWT + GZip| API["Render Backend API<br/>FastAPI · Auth/Revocation · Rate Limit · Cases · PDF"]
    API -->|Local Upload or 7 Demo Presets| ENC["Detached Modality Encoders<br/>4 Compact CNNs (~0.15M) + Clinical/EHR/PCA-16 MLPs"]
    ENC -->|"128-D Tokens + 7-Bit Mask Mᵢ"| CORE["Unified7ModalityFusionNet<br/>Masked Adaptive Gated Attention (85,638 params)"]
    CORE --> HEADS["Decoupled Linear Heads<br/>Diagnosis · T-Stage · Survival"]
    API --> DB[("SQLite / PostgreSQL Ready<br/>Users · Patients · Cases · Reports · Revoked Tokens")]
```

Repository layout:
- `src/` — Reproducible PyTorch architectures, preprocessing, training, calibration, XAI, and path utilities (`pyproject.toml` installs `src*`, `backend*`, `scripts*`).
- `backend/` — FastAPI SaaS API (`auth`, `patients`, `cases`, `inference`, `demo`, `presets`, `registry`, `system`), SQLite WAL persistence with token revocation, sliding-window rate limiter, GZip compression, PDF generator, and cloud scaler artifacts (`backend/artifacts/`).
- `frontend/` — React 19 + TypeScript + Vite SPA with code-split lazy routes, interactive 7-patient Sample Demo Library, explainability viewer, benchmark showcase, and system status monitor.
- `configs/` — YAML experiment, expert, and fusion configuration contracts.
- `outputs/splits/` & `outputs/final_experiments/` — Locked zero-leakage patient splits, trained checkpoints, OOF predictions, and verified CSV metrics.
- `docs/` — Deployment architecture, PostgreSQL migration & backup plan, model cards, and phase engineering reports.

---

## AI Pipeline

1. **Patient Intake & Validation:** Accepts 1–7 uploaded modalities (`PNG`/`JPG`/`TIFF` images `<= 25 MB`; `JSON`/`CSV` clinical/EHR/RNA tables `<= 2 MB`), verifies file signatures via Pillow, and generates a 7-bit binary availability mask `M_i`.
2. **Modality-Specific Feature Extraction:** Active images run through compact GAP-pooled 4-stage CNNs (`~0.15M` params each); active tabular/genomic vectors pass through pre-fitted Z-score/PCA(16) preprocessors (`datasets/` locally or `backend/artifacts/` in cloud containers) into Residual MLPs.
3. **Shared Latent Projection & Masking:** Active `128`-D representations receive modality identity embeddings and pass through `MaskedAdaptiveGatedAttention`, setting attention logits for `m_k = 0` to `-inf` prior to softmax.
4. **Calibrated Inference & Epistemic Uncertainty:** Outputs `head_diagnosis`, `head_t_stage`, or `head_survival` logits, applies validation-fitted `TemperatureScaler` (`T`), and performs `20`-pass MC Dropout to quantify predictive std, entropy, mutual information, and 3-tier clinical triage (`Tier 1 Auto-Report`, `Tier 2 Standard Review`, `Tier 3 Escalate Uncertain`).
5. **Explainability Generation:** Computes live `Grad-CAM` and `Grad-CAM++` overlays on supplied imaging slices, permutation `SHAP` feature attributions on active tabular vectors, and normalized modality attention breakdown.

---

## Features

- **Clinical SaaS Workspace:** Role-based registration/sign-in (`doctor`, `researcher`, `admin`), PBKDF2-HMAC-SHA256 password hashing (310,000 iterations), HS256 JWT authentication with server-side token revocation on `POST /auth/logout`.
- **Patient, Case & Report Longitudinal History:** Full CRUD workflow linking `Patients -> Clinical Cases -> AI Inference -> Diagnostic Reports -> Two-Page Clinical PDF Export`.
- **Privacy-Safe Persistence:** Raw uploaded images and full genomic blobs are never written to disk or persisted inside database rows—only de-identified summaries, attention scores, and calibration metadata are stored.
- **Zero-Auth Public Demo & Research Showcase:** Visitors can run real PyTorch predictions on curated sample patients without uploading files, inspect research benchmarks (`/research`), explore interactive model flow (`/architecture`), and verify live cloud health (`/system-status`).
- **Hardened Cloud Security:** Strict CORS policies, `GZipMiddleware`, configurable sliding-window rate limiting (`429 RATE_LIMIT_EXCEEDED`), security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, HTTPS `Strict-Transport-Security`, `Cache-Control: no-store`), and `X-Request-ID` request tracing.

---

## Demo Mode

MammoSense includes an isolated **Sample Dataset Library** (`DemoService` + `backend/artifacts/*.json`) featuring **seven realistic scenarios** built from verified cohort structures and clearly marked **`Synthetic Demo Data - Not For Clinical Use`**:

| Sample ID | Profile | Active Modalities (`M_i`) | Purpose |
| :--- | :--- | :--- | :--- |
| `demo_early_cancer` | **Patient A — Early Breast Cancer** | Ultrasound, Clinical (`WBCD-30`) | Demonstrates multimodal screening concordant detection |
| `demo_benign_lesion` | **Patient B — Benign Lesion** | Mammography, Clinical (`WBCD-30`) | Demonstrates low-risk calibrated benign triage |
| `demo_high_risk_complete` | **Patient C — High-Risk Staging** | Histopathology, MRI, EHR, RNA_CNV | Full 4-modality TCGA paired baseline (`T1 vs T2+`) |
| `demo_mri_missing` | **Patient D — Missing MRI** | Histopathology, EHR, RNA_CNV | Verifies `w_mri = 0.00%` graceful masking |
| `demo_histopathology_missing` | **Patient E — Missing SVS** | MRI, EHR, RNA_CNV | Verifies resilience without pathology slide |
| `demo_genomic_missing` | **Patient F — Missing Genomic** | Histopathology, MRI, EHR | Verifies staging inference without RNA_CNV sequencing |
| `demo_multimodality_rescue` | **Patient G — Conflicting Imaging** | Mammography, Ultrasound, Clinical | Demonstrates ultrasound + biomarker dense-breast rescue |

---

## Screenshots

The repository stores verified publication and XAI visualizations directly under `outputs/final_experiments/`:

- **Multimodal Missing-Modality Retention Curve:** [`outputs/final_experiments/evaluation/missing_modality_retention.png`](outputs/final_experiments/evaluation/missing_modality_retention.png)
- **Temperature-Scaled Reliability Diagram:** [`outputs/final_experiments/evaluation/reliability_diagram.png`](outputs/final_experiments/evaluation/reliability_diagram.png)
- **Modality Attention Distribution:** [`outputs/final_experiments/evaluation/xai/modality_attention_weights.png`](outputs/final_experiments/evaluation/xai/modality_attention_weights.png)
- **BUSI Ultrasound Noise Robustness Curve:** [`outputs/final_experiments/evaluation/busi_ultrasound_noise.png`](outputs/final_experiments/evaluation/busi_ultrasound_noise.png)
- **Grad-CAM Visual Explanations:** [`gradcam_mammography.png`](outputs/final_experiments/evaluation/xai/gradcam_mammography.png), [`gradcam_ultrasound.png`](outputs/final_experiments/evaluation/xai/gradcam_ultrasound.png), [`gradcam_histopathology_idc.png`](outputs/final_experiments/evaluation/xai/gradcam_histopathology_idc.png), [`gradcam_mri.png`](outputs/final_experiments/evaluation/xai/gradcam_mri.png)
- **Permutation SHAP Explanations:** [`shap_clinical_wbcd.png`](outputs/final_experiments/evaluation/xai/shap_clinical_wbcd.png), [`shap_tcga_ehr.png`](outputs/final_experiments/evaluation/xai/shap_tcga_ehr.png), [`shap_tcga_rna_cnv.png`](outputs/final_experiments/evaluation/xai/shap_tcga_rna_cnv.png)

Live UI views served by `frontend/src/pages/`:
- `/` (`HomePage`), `/analyze` (`AnalyzePage` with 7-patient Demo Mode + Custom Upload), `/results/demo` & `/results/:reportId` (`ResultPage`), `/explainability/demo` & `/explainability/:reportId` (`ExplainabilityPage`), `/workspace` (`WorkspacePage`), `/patients` (`PatientsPage`), `/cases` (`CasesPage`), `/reports` (`ReportsPage`), `/research` (`ResearchPage`), `/architecture` (`ArchitecturePage`), `/system-status` (`SystemStatusPage`), `/profile` (`ProfilePage`).

---

## Live Demo

- **Cloud Blueprints Included:** Pre-configured [`render.yaml`](render.yaml) (FastAPI + CPU PyTorch API) and [`frontend/vercel.json`](frontend/vercel.json) (React SPA).
- **Important Note:** No hosted public URL is hardcoded here until you link the GitHub repository to your Render and Vercel accounts and set `VITE_API_BASE_URL` on Vercel to your live Render `.onrender.com` origin. Once deployed, anonymous users can open `/analyze` and evaluate any of the 7 synthetic sample patients immediately or inspect `/system-status` for live model health.

---

## Technology Stack

- **AI & Scientific Compute:** Python `3.11.11`, PyTorch `>=2.1`, NumPy, Pandas, SciPy, PyArrow, Matplotlib, Pillow
- **Backend API & Security:** FastAPI, Uvicorn (`--proxy-headers`), Pydantic v2, PyJWT (`HS256` + `jti` revocation table), SQLite WAL (PostgreSQL migration documented)
- **Frontend SaaS:** React `19`, TypeScript, React Router, Vite (`manualChunks` code splitting), Tailwind / custom clinical CSS
- **Cloud & Containers:** Render (`render.yaml`, `runtime.txt`, `Procfile`), Vercel (`frontend/vercel.json`), Docker (`Dockerfile`, `.dockerignore`)

---

## Installation

```bash
# 1. Clone repository
git clone https://github.com/lakshyasinghal08/BreastCancer-Multimodal-AI.git
cd BreastCancer-Multimodal-AI

# 2. Install CPU PyTorch + backend dependencies + editable local package (src + backend + scripts)
python -m pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r backend/requirements.txt
pip install --no-deps --no-build-isolation -e .

# 3. Install frontend dependencies
cd frontend
npm ci
cd ..
```

---

## Environment Setup

Copy example files and configure secrets cleanly (never commit real `.env` files or secrets):

- **Backend ([`backend/.env.example`](backend/.env.example)):**
  - `MAMMOSENSE_ENV`: `development` or `production`
  - `MAMMOSENSE_JWT_SECRET`: Strong `32+` char random signing secret (auto-generated by `render.yaml` on Render)
  - `MAMMOSENSE_CORS_ORIGINS`: Comma-separated allowed origins (e.g., `https://your-app.vercel.app`)
  - `MAMMOSENSE_CORS_ORIGIN_REGEX`: Regex for Vercel preview URLs (`^https://.*\.vercel\.app$`)
  - `MAMMOSENSE_DATABASE_URL`: `sqlite:///backend/data/mammosense.db` locally or `sqlite:////var/data/mammosense.db` on Render Persistent Disk
  - `MAMMOSENSE_DEVICE`: `cpu` or `auto`
  - `MAMMOSENSE_RATE_LIMIT_PER_MIN`: Requests per IP per 60s (`120` default in dev/prod)
- **Frontend ([`frontend/.env.example`](frontend/.env.example) & [`frontend/.env.production`](frontend/.env.production)):**
  - `VITE_API_BASE_URL`: Backend URL (`http://127.0.0.1:8000` locally, `https://<service>.onrender.com` on Vercel)
  - `VITE_API_TIMEOUT_MS`: `90000` (covers Render cold starts)

---

## Local Development

Run backend and frontend concurrently in two terminals:

```bash
# Terminal 1 — FastAPI Backend (works from root OR inside backend/)
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
# Alternative inside backend/:
# cd backend && uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2 — React Vite Dev Server (proxies /api -> 127.0.0.1:8000)
cd frontend
npm run dev
```

Verify locally with automated suites:

```bash
python -m unittest discover -s tests -v
python -m backend.live_server_smoke
python -m scripts.validate_repository
cd frontend && npm run build
```

---

## Deployment

### Backend on Render ([`render.yaml`](render.yaml))
1. Connect this repository in **Render -> Blueprints** (or Web Service using repository root `.`).
2. Render builds CPU-only PyTorch and installs `-e .` so `from src...` and `uvicorn app.main:app` / `uvicorn backend.app.main:app` resolve identically without `sys.path` hacks.
3. Start command:
   ```bash
   uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT --proxy-headers --forwarded-allow-ips="*"
   ```
4. Set `MAMMOSENSE_CORS_ORIGINS` to your deployed Vercel domain and verify `GET /health` & `GET /system/status`.
5. For persistent user/report storage across Render deploys, attach a Persistent Disk at `/var/data` (`MAMMOSENSE_DATABASE_URL=sqlite:////var/data/mammosense.db`) or follow the PostgreSQL & backup plan in [`docs/deployment/DATABASE_DEPLOYMENT.md`](docs/deployment/DATABASE_DEPLOYMENT.md).

### Frontend on Vercel ([`frontend/vercel.json`](frontend/vercel.json))
1. Import this repository in **Vercel** with Root Directory set to `frontend` and Framework Preset `Vite`.
2. Set environment variable `VITE_API_BASE_URL` to your live Render URL (`https://<your-render-service>.onrender.com`) and `VITE_API_TIMEOUT_MS=90000`.
3. `frontend/vercel.json` handles SPA client rewrites (`/(.*) -> /index.html`) across all routes (`/`, `/login`, `/register`, `/workspace`, `/patients`, `/cases`, `/analyze`, `/results`, `/explainability`, `/research`, `/architecture`, `/system-status`, `/profile`) plus security headers.

See [`docs/deployment/DEPLOYMENT_ARCHITECTURE.md`](docs/deployment/DEPLOYMENT_ARCHITECTURE.md) for Docker and offline CLI (`src.deployment`) instructions.

---

## API Documentation

Interactive Swagger UI is exposed at `/docs` and OpenAPI schema at `/openapi.json`. Key endpoints:

| Domain | Method & Path | Auth | Purpose |
| :--- | :--- | :--- | :--- |
| **System** | `GET /health` | Public | Model heartbeat, active parameter count, DB check |
| **System** | `GET /system/status` | Public | Full deployment health, RSS memory, artifact status |
| **Auth** | `POST /auth/register`, `POST /auth/login` | Public | Create account / sign in returning HS256 JWT |
| **Auth** | `POST /auth/logout`, `GET /auth/me` | Bearer | Revoke JWT server-side (`jti`) / inspect current user |
| **Patients** | `POST /patients`, `GET /patients`, `GET/DELETE /patients/{id}` | Bearer | Longitudinal patient CRUD scoped by owner/admin |
| **Cases** | `POST /cases`, `GET /cases`, `GET/PATCH/DELETE /cases/{id}` | Bearer | Case lifecycle & workspace stats (`GET /workspace/summary`) |
| **Reports** | `GET /reports`, `GET /reports/{id}`, `GET /reports/{id}/pdf` | Bearer | Persisted diagnostic reports & 2-page PDF export |
| **Explainability** | `GET /explainability/{report_id}` | Bearer | Stored Grad-CAM / SHAP / modality weights summary |
| **Inference** | `POST /predict` | Optional | Live 1–7 modality inference (saves report if `case_id` supplied) |
| **Demo Showcase** | `GET /demo/cases`, `GET /demo/cases/{id}`, `POST /demo/report/pdf` | Public | Controlled 7-patient synthetic demo library & watermarked PDF |
| **Presets & Research** | `GET /presets/{id}`, `GET /models`, `GET /benchmarks` | Public | Real test presets, checkpoint metadata, verified CSV tables |

---

## Dataset Information

- **Clean Verified Total:** `2,685` unique de-identified patients partitioned patient-disjointly into **`1,890` train / `404` validation / `405` test** with **`0` cross-split overlaps** ([`outputs/final_experiments/phase1_audit_report.json`](outputs/final_experiments/phase1_audit_report.json)).
- **Cohort Breakdown ([`outputs/final_experiments/phase1_manifest_summary.csv`](outputs/final_experiments/phase1_manifest_summary.csv)):**
  - `CBIS-DDSM` Mammography: `561` patients (`881` clean images) — Benign vs Malignant
  - `BUSI` Ultrasound: `780` patients (`780` images) — Benign vs Malignant
  - `IDC` + `TCGA SVS` Histopathology: `344` patients (`301,627` patches/tiles)
  - `TCGA-BRCA` MRI: `122` patients (`173,487` slices) — Pathologic T-Stage (`T1` vs `T2+`)
  - `WBCD` Clinical: `569` patients (`30` FNA features) — Benign vs Malignant
  - `BRCA` / `TCGA` EHR: `334` patients (`47` paired with `TCGA-BRCA`)
  - `GSE45827` + `TCGA RNA_CNV-331` Genomic: `259` patients (`122` paired `TCGA RNA_CNV-331` compressed via fold-isolated `PCA-16`)
- **Real Paired Cardinality:** `k=1`: `2,563`, `k=2`: `1`, `k=3`: `80`, `k=4`: `41`, `k=5..7`: `0`. Raw datasets remain untouched on disk and excluded from git via `.gitignore`.

---

## Research Results

All metrics below are directly reproduced from [`outputs/final_experiments/master_results_table.csv`](outputs/final_experiments/master_results_table.csv) and [`outputs/final_experiments/evaluation/`](outputs/final_experiments/evaluation):

### Track B — Paired `TCGA-BRCA` 5-Fold Patient-Disjoint CV (`n = 122`, T1 vs T2+, PCA-16)

| Model | Params | Size (MB) | CPU Latency (ms) | CV ROC-AUC (Mean±SD) | CV F1 (Mean±SD) | OOF ROC-AUC | Temp-Scaled ECE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ConcatFusionNet (Zero-Pad)** | 157,442 | 0.601 | 1.242 | 0.5007 ± 0.1731 | 0.5803 ± 0.1607 | 0.4461 | 0.1734 |
| **LateFusionEnsemble** | 93,454 | 0.356 | 2.534 | 0.5235 ± 0.1091 | 0.5608 ± 0.1190 | 0.5031 | 0.1209 |
| **MammoSense Proposed (Masked Attn + Dropout)** | **85,638** | **0.327** | **1.579** | **0.5701 ± 0.1027** | **0.6454 ± 0.0863** | **0.5286** | **0.1250** |

### Calibration, XAI Faithfulness & Missing-Modality Verification
- **Strict Zero Weight on Absent Modalities:** `max_weight_when_absent == 0.0` across all `75` patients missing EHR and `7` patients missing Histopathology (`modality_attention_weights.csv`).
- **Quantitative XAI Faithfulness (`faithfulness_ablation.csv`):** Masking the highest-weighted active modality (`w_max`) shifts predictions by mean `|ΔP| = 0.3049` (`36.07%` decision flips) vs `|ΔP| = 0.0115` (`0.82%` flips) when masking `w_min` (`faithful_gating_verified = True`).
- **Temperature Scaling Calibration:** Reduced ECE from `0.3408` to `0.1250` and Brier Score from `0.3723` to `0.2615` (`20` MC Dropout passes, mean MC std `0.1194`).
- **Clinical Triage Stratification (`n = 122`):** `Tier 1 Auto-Report`: `26` (`21.31%`, mean MC std `0.0224`); `Tier 2 Standard Review`: `39` (`31.97%`, mean MC std `0.0600`); `Tier 3 Escalate Uncertain`: `57` (`46.72%`, mean MC std `0.2044`).

---

## Limitations

1. **Paired Sample Size Constraint:** Only `122` `TCGA-BRCA` patients on disk possess multi-modality pairings ($k \in [2,4]$), limiting statistical power for pairwise DeLong comparisons on smaller subgroups (`n = 41..47` when EHR overlaps).
2. **Noise Sensitivity on Unpaired Ultrasound (`BUSI`, `n = 116`):** While clean BUSI achieves `0.7689` ROC-AUC, strong Gaussian (`0.2–0.3`), Salt & Pepper (`0.05–0.1`), and Speckle (`0.35`) corruptions degrade sensitivity, reflecting single-modality CNN vulnerability under synthetic sensor artifacts.
3. **Research Validation Scope:** Predictions have not undergone prospective multi-center clinical trials or regulatory review and require clinician oversight.

---

## Future Work

- Multi-institutional prospective federated evaluation with larger paired (`k >= 4`) multimodal oncology cohorts and survival endpoints.
- Managed PostgreSQL + S3/object-storage integration for multi-worker hospital cluster horizontal scaling (blueprinted in [`docs/deployment/DATABASE_DEPLOYMENT.md`](docs/deployment/DATABASE_DEPLOYMENT.md)).
- DICOM PACS / HL7 FHIR adapter integration and ultrasound speckling/adversarial noise augmentation training.

---

## Citation

If you use MammoSense or its reproducible evaluation suite in academic research, please cite [`CITATION.cff`](CITATION.cff):

```bibtex
@article{mammosense2026,
  title   = {Multimodal Deep Learning for Breast Cancer Diagnosis, Staging, and Risk Stratification Across Seven Clinical Modalities},
  author  = {Multimodal Breast Cancer AI Collaborative Research Consortium},
  year    = {2026},
  note    = {MammoSense Clinical Decision Support System Framework}
}
```

---

## License

This project is licensed under the **MIT License** — see [`LICENSE`](LICENSE) for full details.
