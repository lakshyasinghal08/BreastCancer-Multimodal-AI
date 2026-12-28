<div align="center">

<br />

# MammoSense

### Missing-Modality-Resilient, Lightweight & Explainable Multimodal Breast Cancer CDSS

<p>
  <strong>Unified 7-Modality Adaptive Gated Fusion</strong> &bull;
  <strong>Grad-CAM &amp; Permutation SHAP</strong> &bull;
  <strong>Calibrated Triage &amp; Public Demo Mode</strong>
</p>

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-0f172a?style=for-the-badge&logo=python&logoColor=white)](#-quick-start)
[![PyTorch 2.x](https://img.shields.io/badge/PyTorch-85%2C638%20Fusion%20Params-1e3a8a?style=for-the-badge&logo=pytorch&logoColor=white)](#-research-architecture--innovation)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI%20%2B%20SQLite-059669?style=for-the-badge&logo=fastapi&logoColor=white)](#-system-architecture)
[![React 19 + TypeScript](https://img.shields.io/badge/Frontend-React%2019%20%2B%20Vite-0284c7?style=for-the-badge&logo=react&logoColor=white)](#-system-architecture)
[![Deploy Render + Vercel](https://img.shields.io/badge/Deploy-Render%20%2B%20Vercel-4338ca?style=for-the-badge&logo=vercel&logoColor=white)](#-cloud-deployment-render--vercel)
[![License: MIT](https://img.shields.io/badge/License-MIT-334155?style=for-the-badge)](LICENSE)

<br />

[Architecture](#-system-architecture) &bull;
[Research Innovation](#-research-architecture--innovation) &bull;
[Verified Benchmarks](#-verified-benchmarks-outputsfinal_experiments) &bull;
[Sample Data Demo Mode](#-dual-clinical-workflow--sample-data-mode) &bull;
[Cloud Deploy](#-cloud-deployment-render--vercel) &bull;
[Verification](#-testing--verification)

</div>

---

> **Clinical Governance Notice:** MammoSense is an academic **Clinical Decision Support System (CDSS)** research platform and is **not** cleared for standalone medical diagnosis. Synthetic demo personas (`DEMO-PAT-*`) are strictly isolated from patient databases and explicitly stamped **`Synthetic Demo Data - Not For Clinical Use`**. All research figures below originate strictly from frozen local cohorts (`datasets/`) and verified experiment logs (`outputs/final_experiments/`).

---

## ⚡ At a Glance

<table>
  <tr>
    <td width="25%" valign="top">
      <h3>85,638 Params</h3>
      <sub><b>0.327 MB</b> fusion core (<code>final_proposed_7mod.pt</code>) &mdash; 14.11M microarray network cleanly detached.</sub>
    </td>
    <td width="25%" valign="top">
      <h3>1.58 ms CPU</h3>
      <sub>Real-time CPU inference (<code>2.60 ms</code> p95) with <b>0.4356 MFLOPs</b> per forward pass.</sub>
    </td>
    <td width="25%" valign="top">
      <h3>0.00% Ghost Weight</h3>
      <sub>Explicit 7-bit masking (<code>M<sub>i</sub></code>) forces unavailable modalities to <code>-&infin;</code> before softmax.</sub>
    </td>
    <td width="25%" valign="top">
      <h3>0 Leakage Splits</h3>
      <sub><b>2,685</b> unique namespaced patients (<code>1,890 / 404 / 405</code>) + 5-fold stratified TCGA CV.</sub>
    </td>
  </tr>
</table>

---

## 🎯 Why MammoSense?

Real-world breast oncology clinics rarely possess all imaging scans, histopathology slides, EHR charts, and transcriptomic assays simultaneously. Naive fusion systems fail at inference time or ingest zero-padded vectors that silently distort risk probabilities.

MammoSense solves this end-to-end inside a **calibrated, explainable SaaS CDSS**:

1. **Zero-Crash Missing-Modality Resilience:** Accept any subset ($k = 1 \dots 7$) of radiology, pathology, clinical biomarkers, EHR, or genomic profiles without crashing or distorting attention weights.
2. **Strict Coalition Explainability:** Live **Grad-CAM / Grad-CAM++** lesion overlays, **Permutation SHAP** tabular drivers, and quantitatively verified attention faithfulness.
3. **Safety-First Triage Calibration:** Validation-fit **Temperature Scaling** (ECE `0.3408 → 0.1250`) paired with **20-pass MC Dropout** uncertainty routing uncertain cases to Tier 3 specialist escalation.
4. **Immediate Try-Without-Files Showcase:** Public **Use Sample Data** workflow lets reviewers, mentors, and judges run live PyTorch inference and download a watermarked 2-page PDF report without uploading private medical scans.

---

## 🏗 System Architecture

```mermaid
flowchart LR
    UI["Vercel Edge SPA<br/>React 19 + TypeScript + Vite"] -->|HTTPS JSON + Bearer JWT| API["Render FastAPI Service<br/>Auth · Cases · DemoService · PDF"]
    API -->|Upload or Sample Data| EXT["Detached Modality Extractors<br/>CNN Vision (~0.15M) + Clinical/EHR/PCA-16 MLPs"]
    EXT -->|"128-D Tokens + 7-Bit Mask Mᵢ"| FUSE["Unified7ModalityFusionNet<br/>Masked Adaptive Gated Attention (85,638 params)"]
    FUSE --> HEAD["Decoupled Task Heads<br/>Diagnosis · T-Stage · Survival"]
    HEAD --> XAI["Temp Scaling + 20-Pass MC Dropout<br/>Grad-CAM / ++ · SHAP · 2-Page PDF"]
    API <--> DB[("SQLite WAL / PostgreSQL<br/>(Demo Mode Strictly Excluded)")]
```

### Clean Modular Repository

| Directory | Responsibility |
| :--- | :--- |
| [`backend/`](backend/) | Production FastAPI service: JWT auth (`PBKDF2-HMAC-SHA256`), RBAC, SQLite persistence, live PyTorch inference, isolated `DemoService`, cloud `runtime_artifacts`, and 2-page PDF generation |
| [`frontend/`](frontend/) | Code-split React 19 + TypeScript + Vite SaaS client (`72` transformed modules, Vercel SPA routing, interactive Upload & Sample Data flows, Result & Explainability views) |
| [`src/`](src/) | Core PyTorch modality encoders, `Unified7ModalityFusionNet`, Temperature Scaler, Grad-CAM/Grad-CAM++/SHAP explainers, profiler, and leakage-free data pipeline |
| [`outputs/final_experiments/`](outputs/final_experiments/) | Frozen trained checkpoints (`7` detached runtime `.pt` files tracked for cloud deploy), ablations, calibration audits, noise curves, and DeLong/McNemar statistics |
| [`docs/`](docs/) | [API Documentation](docs/API_DOCUMENTATION.md), [System Architecture](docs/architecture/SYSTEM_ARCHITECTURE.md), [Cloud Deployment Guide](docs/deployment/DEPLOYMENT_ARCHITECTURE.md), and [Database Deployment](docs/deployment/DATABASE_DEPLOYMENT.md) |
| [`tests/`](tests/) | Automated `unittest` suite (`57` tests covering splits, checkpoints, Auth/RBAC, DB persistence, cloud artifact equivalence, CORS preflight, and isolated Demo workflows) |

---

## 🔬 Research Architecture & Innovation

<table>
  <thead>
    <tr>
      <th>Pillar</th>
      <th>Mechanism Implemented</th>
      <th>Verified Quantitative Outcome</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>Missing-Modality Masking (<code>M<sub>i</sub></code>)</b></td>
      <td><code>e<sub>k</sub></code> masked to <code>-&infin;</code> whenever <code>M<sub>i,k</sub> == 0</code>, paired with stochastic Modality Dropout (<code>p = 0.25</code>)</td>
      <td><code>0.00%</code> weight verified programmatically on absent slots; retains <b>99.68%</b> AUC dropping SVS &amp; <b>117.24%</b> dropping RNA_CNV</td>
    </tr>
    <tr>
      <td><b>Shortcut-Free Multi-Task Heads</b></td>
      <td>Decoupled linear heads (<code>head_diagnosis</code>, <code>head_t_stage</code>, <code>head_survival</code>) atop regularized <code>R<sup>128</sup></code> gated tokens</td>
      <td>Prevents cross-cohort benign-vs-malignant leakage; fold-isolated <code>StandardScaler + PCA(16)</code> prevents 331-gene overfitting</td>
    </tr>
    <tr>
      <td><b>Causal XAI Faithfulness</b></td>
      <td>Live <code>Grad-CAM</code>, <code>Grad-CAM++</code>, permutation <code>SHAP</code>, and attention perturbation ablation checks</td>
      <td>Masking <code>w<sub>max</sub></code> shifts prediction by <code>0.3049 &plusmn; 0.2949</code> (<code>36.07%</code> flips) vs. <code>0.0115 &plusmn; 0.0236</code> for <code>w<sub>min</sub></code></td>
    </tr>
    <tr>
      <td><b>Calibration &amp; Clinical Triage</b></td>
      <td>Validation-fit Temperature Scaling + 20-pass MC Dropout epistemic agreement</td>
      <td>ECE reduced <code>0.3408 &rarr; 0.1250</code>; Brier <code>0.3723 &rarr; 0.2615</code>; Triage splits <code>21.31% / 31.97% / 46.72%</code></td>
    </tr>
  </tbody>
</table>

---

## 📊 Verified Benchmarks (`outputs/final_experiments/`)

Evaluated under strict two-track patient separation across **2,685** clean patients (`CBIS_P_*`, `BUSI_*`, `HISTO_*`, `CLIN_*`, `GSE_*`, `TCGA-*`):

<details open>
<summary><b>Track A &amp; Track B Performance Summary (Click to collapse)</b></summary>

| Track / Model | Evaluation Protocol (`n`) | Accuracy | F1-Score | ROC-AUC (or Mean ± SD) | PR-AUC | Parameters (`MB`) |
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

- **Unified Multi-Task Verification:** `Head A (diagnosis)` test (`n=342`): **`ROC-AUC = 0.8822`**, `PR-AUC = 0.8873`; `Head B (t_stage)` CV (`n=122`): `0.5701 ± 0.1027`; `Head C (survival)` test (`n=48`): `0.5798`.
- **Honest Scientific Scope:** Paired multi-modality overlap is bounded to `N = 122` TCGA-BRCA cases (`k = 2..4`), yielding underpowered DeLong comparisons (`p = 0.0958` vs Concat, `p = 0.5476` vs LateFusion).

</details>

---

## 🧪 Dual Clinical Workflow & Sample Data Mode

MammoSense offers two cleanly separated evaluation experiences on `/analyze`:

| Mode | Access | Data Source | Persistence & PDF Watermark |
| :--- | :--- | :--- | :--- |
| **Option 1: Upload Your Own Data** | Authenticated Workspace (`/workspace`, `/patients`, `/cases`, `/analyze`) or Anonymous Upload | User-uploaded imaging scans (`.png/.jpg/.tif`) & tabular CSV/JSON | Saved to SQLite/PostgreSQL when signed in (`MammoSense_Report_*.pdf`, raw scans excluded) |
| **Option 2: Use Sample Data** | **Public — No Login Required** (`Home → Analyze → Use Sample Data → /results/demo`) | Controlled synthetic demo personas (`DEMO-PAT-001`..`004`) paired with real model-compatible modalities | **0 DB writes guaranteed**; Demo Result, Explainability (`/explainability/demo`), and Demo PDF stamped **`Synthetic Demo Data - Not For Clinical Use`** |

---

## 🚀 Quick Start

### Local Development (Two Terminals)

```powershell
# 1. Start FastAPI Backend (from repository root)
cp backend/.env.example backend/.env
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

```powershell
# 2. Start React + TypeScript Frontend
cd frontend
cp .env.example .env.local
npm install
npm run dev -- --host 127.0.0.1 --port 5173
```

- **Web Platform:** `http://127.0.0.1:5173`
- **Sample Data Demo:** `http://127.0.0.1:5173/analyze?mode=sample`
- **Swagger / OpenAPI Docs:** `http://127.0.0.1:8000/docs`

---

## ☁️ Cloud Deployment (Render + Vercel)

MammoSense deploys cleanly from GitHub without pushing multi-gigabyte `datasets/`:

1. **Backend on Render ([`render.yaml`](render.yaml)):**
   - Uses CPU-only PyTorch wheels (`--index-url https://download.pytorch.org/whl/cpu`) and `uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT`.
   - Boots cleanly using the `7` git-whitelisted runtime checkpoints (`~9.4 MB`) + pre-fitted scalers/presets in `backend/artifacts/` (`~4.9 MB`).
   - Set `MAMMOSENSE_CORS_ORIGINS=https://<your-app>.vercel.app` and override `MAMMOSENSE_JWT_SECRET` (auto-generated by Blueprint).
2. **Frontend on Vercel ([`frontend/vercel.json`](frontend/vercel.json)):**
   - Set **Root Directory = `frontend`**, Framework = `Vite`, Build Command = `npm run build`, Output Directory = `dist`.
   - Set Environment Variables: `VITE_API_BASE_URL=https://<your-render-service>.onrender.com` and `VITE_API_TIMEOUT_MS=90000`.
3. **Database Persistence:** See [`docs/deployment/DATABASE_DEPLOYMENT.md`](docs/deployment/DATABASE_DEPLOYMENT.md) for Render Persistent Disk SQLite setup (`/var/data/mammosense.db`) and PostgreSQL migration instructions.

---

## ✅ Testing & Verification

```bash
# Run complete 57-test backend, ML pipeline, cloud artifact & demo isolation suite
python -m unittest discover -s tests -v

# Verify live HTTP Uvicorn server startup & multimodal endpoints
python -m backend.live_server_smoke

# Verify strict TypeScript compilation & code-split Vite production bundle
cd frontend && npm run build
```

<div align="center">
  <sub>Built with PyTorch &bull; FastAPI &bull; React 19 &bull; Zero-Fabrication Research Architecture</sub>
</div>
