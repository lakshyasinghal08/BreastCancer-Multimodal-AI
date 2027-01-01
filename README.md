<div align="center">

<br />

# MammoSense

### Missing-Modality-Resilient, Lightweight & Explainable Multimodal Breast Cancer Clinical Decision Support System

<p>
  <strong>7-Modality Masked Adaptive Gated Attention</strong> &bull;
  <strong>Live Grad-CAM / Grad-CAM++ &amp; Permutation SHAP</strong> &bull;
  <strong>Calibrated 3-Tier Uncertainty Triage &amp; Cloud SaaS</strong>
</p>

<p>
  <a href="#api-reference"><img src="https://img.shields.io/badge/API-Render%20Live%20FastAPI-0f766e?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI on Render" /></a>
  <a href="#deployment-render--vercel"><img src="https://img.shields.io/badge/Web%20App-Vercel%20React%2019-0284c7?style=for-the-badge&logo=vercel&logoColor=white" alt="React on Vercel" /></a>
  <a href="#verified-model-performance"><img src="https://img.shields.io/badge/Fusion%20Core-85%2C638%20Params%20(0.327%20MB)-1e3a8a?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch Fusion Core" /></a>
  <a href="#verified-model-performance"><img src="https://img.shields.io/badge/CPU%20Latency-1.579%20ms-4338ca?style=for-the-badge" alt="CPU Latency 1.579 ms" /></a>
  <a href="#testing--verification"><img src="https://img.shields.io/badge/Automated%20Tests-Passing%20Unit%20%26%20API-15803d?style=for-the-badge" alt="Automated Tests Passing" /></a>
  <a href=".github/workflows/ci.yml"><img src="https://img.shields.io/badge/CI%2FCD-GitHub%20Actions-1e293b?style=for-the-badge&logo=githubactions&logoColor=white" alt="GitHub Actions CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-334155?style=for-the-badge" alt="MIT License" /></a>
</p>

<p>
  <a href="#why-mammosense">Why MammoSense</a> &bull;
  <a href="#system-architecture">Architecture</a> &bull;
  <a href="#real-datasets--leak-free-splits">Datasets</a> &bull;
  <a href="#verified-model-performance">Benchmarks &amp; Figures</a> &bull;
  <a href="#ieee-research-publication">IEEE Publication</a> &bull;
  <a href="#enterprise-saas-platform">SaaS &amp; MLOps</a> &bull;
  <a href="#advanced-explainable-ai">Counterfactual XAI</a> &bull;
  <a href="#quickstart-local-setup">Quickstart</a> &bull;
  <a href="#api-reference">API v1/v2</a>
</p>

</div>

---

> [!IMPORTANT]
> **Clinical Safety & Scientific Integrity Notice**
> MammoSense is a research **Clinical Decision Support System (CDSS)** and is **not** approved for standalone clinical diagnosis. Every predicted likelihood, uncertainty interval, triage tier, and visual explanation requires confirmation by a board-certified radiologist, pathologist, or multidisciplinary tumor board. Built-in showcase patients (`Patient A`–`Patient J`) pair controlled synthetic personas with real held-out test records and are labeled **`Synthetic Demo Data - Not For Clinical Use`**. Every number in this README originates directly from verified files in [`datasets/`](datasets) and frozen evaluation logs in [`outputs/final_experiments/`](outputs/final_experiments).

---

## Why MammoSense?

In real oncology clinics, a patient almost never arrives with all seven imaging, clinical, pathology, and genomic tests completed at the same time. An outpatient screening clinic may only have an ultrasound and fine-needle aspirate (FNA) biomarkers; a surgical consult may have a biopsy slide and MRI without genomic sequencing.

| Challenge in Real Hospitals | Conventional Multimodal AI | **MammoSense** (`Unified7ModalityFusionNet`) |
| :--- | :--- | :--- |
| **Missing patient exams** (`1–6` missing inputs) | Crashes or fills missing slots with `0.0` vectors that distort risk logits | **7-Bit Mask Gate ($M_i$)** sets absent slots to $-\infty$ pre-softmax, guaranteeing **$w_k = 0.0$ exactly** |
| **Heavyweight deployment footprint** | Bundles `14M+` probe encoders that fail on CPU/edge containers | **Detached pipeline:** `85,638` fusion params (`0.327 MB`), **`1.579 ms`** CPU latency; `14.11M` GSE45827 isolated |
| **Overconfident raw probabilities** | Uncalibrated logits misrepresent borderline or incomplete cases | **Temperature Scaling** (`-63%` ECE) + **20-Pass MC Dropout** stratifies into 3 actionable clinical triage tiers |
| **Opaque "black-box" risk scores** | Single score with zero verifiable visual or tabular evidence | **Dual-perspective XAI:** live **Grad-CAM / Grad-CAM++** heatmaps, **Permutation SHAP**, and verified faithfulness checks |
| **Research code stuck in notebooks** | Scripts inaccessible to clinicians, reviewers, or judges | **Production Cloud SaaS:** FastAPI + SQLite WAL/PostgreSQL + React 19 TypeScript + 2-page PDF reports |

---

## Core Capabilities at a Glance

- **Any-Subset 7-Modality Fusion (`M_i` Gate + Stochastic Modality Dropout):** Accepts any non-empty subset (`1` to `7`) of Mammography, Ultrasound, Histopathology, Breast MRI, Clinical Biomarkers, EHR, and Genomic `RNA_CNV`, dynamically re-normalizing attention weights across only the present exams.
- **Mathematically Verified Zero-Weight Exclusion:** Across all held-out missing-modality audits (`75` absent EHR cases, `7` absent Histopathology cases), `max_weight_when_absent == 0.0`.
- **Quantitative XAI Faithfulness:** Removing the highest-weighted modality ($w_{\max}$) shifts predicted risk by **`0.3049`** (`36.07%` decision flip rate) versus **`0.0115`** (`0.82%` flip rate) when removing the lowest-weighted modality ($w_{\min}$).
- **Instant Zero-Login Demo Library + Full Clinical SaaS:** Try `10` realistic clinical scenarios (`Patient A`–`Patient J`) immediately on `/analyze?mode=sample`, or sign in (`doctor` / `researcher` / `admin`) for patient registries, longitudinal case tracking, and downloadable 2-page A4 PDF reports.
- **Production Operations, MLOps & Security:** Exposes SHA-256 checkpoint verification (`/mlops`), Admin-only governance & structured audit logs (`/admin`, `/logs`), real usage/latency monitoring (`/monitoring`), System Status (`/system-status`), `/api/v1` + `/api/v2` versioning, sliding-window rate limiting, and structured Trace ID error recovery.
- **Cloud-Native & 512 MB Container Resilient:** Uses detached pre-fitted runtime artifacts in [`backend/artifacts/`](backend/artifacts) so FastAPI boots in low-memory containers (Render Free) without requiring multi-gigabyte raw `datasets/` on disk.

---

## System Architecture

### 1. Full-Stack Cloud & Inference Flow

```mermaid
flowchart LR
    U["Clinician / Reviewer Browser"] --> V["Vercel Edge CDN<br/>React 19 · TypeScript · Vite<br/>lazyWithRetry + Chunk Recovery"]
    V -->|"HTTPS REST + Bearer JWT + GZip<br/>CORS + Transient Retry"| R["Render FastAPI Backend<br/>/, /health, /ready, /predict<br/>Rate Limiter · Auth/RBAC · PDF"]
    R -->|"Uploaded Exams or 7 Demo Presets"| E["Detached Encoders<br/>4 Compact CNNs + Clinical/EHR/PCA-16 MLPs"]
    E -->|"128-D Tokens + 7-Bit Mask Mᵢ"| F["Unified7ModalityFusionNet<br/>Masked Adaptive Gated Attention<br/>85,638 Params · 0.327 MB"]
    F --> H["Decoupled Task Heads + Triage<br/>Diagnosis · T-Stage · Survival<br/>Temp Scaling + 20-Pass MC Dropout"]
    R <--> DB[("SQLite WAL / PostgreSQL Ready<br/>Users · Patients · Cases · Reports · Revoked Tokens")]
```

### 2. Missing-Modality Gating & Clinical Triage Pipeline

```mermaid
flowchart TD
    IN["Any Subset of 1–7 Patient Modalities"] --> MASK["Build 7-Bit Availability Mask Mᵢ ∈ {0, 1}⁷"]
    MASK --> TOK["Project Active Modalities to Shared R¹²⁸ Latent Space"]
    TOK --> GATE["Attention Logits eₖ = vᵀ tanh(W_g zₖ + b_g)<br/>Set eₖ = -∞ where Mₖ = 0"]
    GATE --> SOFT["Softmax → Exact wₖ = 0.0 for Missing Modalities<br/>Fused Context z = Σ wₖ · zₖ"]
    SOFT --> CAL["Temperature Scaling + 20-Pass MC Dropout Uncertainty (σ)"]
    CAL --> T1{"σ ≤ 0.08 &<br/>Conf ≥ 65%?"}
    T1 -- "Yes" --> AUTO["Tier 1 — AutoReport<br/>High-Confidence Priority Confirmation"]
    T1 -- "No" --> T3{"σ > 0.14 or<br/>Conf < 56%?"}
    T3 -- "Yes" --> ESC["Tier 3 — EscalateUncertain<br/>MDT / Senior Specialist Review"]
    T3 -- "No" --> REV["Tier 2 — StandardReview<br/>Standard Clinician Correlation"]
```

### Architecture Layers

| Layer | Directory | Responsibilities |
| :--- | :--- | :--- |
| **ML Core** | [`src/`](src) | Patient-disjoint split engine, image/tabular preprocessing, detached CNN/MLP encoders, `Unified7ModalityFusionNet`, `TemperatureScaler`, `GradCAM`/`GradCAMPlusPlus`, Permutation SHAP, and `ModelProfiler` |
| **API Backend** | [`backend/`](backend) | FastAPI app factory, startup validation (`ensure_ephemeral_runtime_dirs`, `run_startup_validation`), PBKDF2-HMAC-SHA256 + HS256 JWT + SQLite `revoked_tokens`, sliding-window rate limiter, in-memory Pillow Grad-CAM overlays, 2-page Matplotlib PDF report generator |
| **Cloud Artifacts** | [`backend/artifacts/`](backend/artifacts) | Pre-fitted non-PHI tabular scalers (`tabular_runtime_meta.json`, `tabular_runtime_state.npz`) + `4` held-out demo preset JSONs backing `7` showcase cases |
| **Web Frontend** | [`frontend/`](frontend) | React 19 + TypeScript + Vite SPA, `lazyWithRetry` + `vite:preloadError` chunk recovery, `ErrorBoundary` recovery UI, URL/retry hardening (`env.ts`, `api.ts`), and custom SaaS component library |
| **Verification** | [`tests/`](tests) | `84` automated `unittest` cases spanning splits, preprocessing, unimodal experts, multimodal fusion, XAI faithfulness, FastAPI auth/RBAC/CRUD/PDF endpoints, enterprise multi-tenancy, and Render/Vercel cloud config |

---

## Real Datasets & Leak-Free Splits

All training and validation use **real local cohorts only**, partitioned strictly by **namespaced patient ID** (`CBIS_P_*`, `BUSI_*`, `HISTO_*`, `CLIN_*`, `GSE_*`, `TCGA-*`), eliminating cross-cohort numeric ID collisions (e.g., raw ID `8913` shared between WBCD and IDC).

- **Total Clean Patients:** `2,685` (`477,815` total verified clean samples)
- **Global Patient-Disjoint Split:** **`1,890` Train / `404` Validation / `405` Test** — verified **`0` patient overlap** across all splits ([`outputs/final_experiments/phase1_audit_report.json`](outputs/final_experiments/phase1_audit_report.json))
- **Paired Multimodal Track (`TCGA-BRCA`):** **`122` paired patients** evaluated via **5-fold patient-disjoint CV** (`fold_0`: `26`, `fold_1`: `25`, `fold_2`: `24`, `fold_3`: `24`, `fold_4`: `23`), with natural missingness (`k = 2`: `1`, `k = 3`: `80`, `k = 4`: `41`)

<details>
<summary><strong>View Full 7-Modality Cohort Breakdown Table (verified from <code>phase1_manifest_summary.csv</code>)</strong></summary>

| Slot | Modality | Cohort Source | Clinical Task | Clean Patients | Clean Samples | Split (Train / Val / Test) |
| :---: | :--- | :--- | :--- | :---: | :---: | :---: |
| `0` | **Mammography** | `CBIS-DDSM` | Screening Diagnosis | `561` | `881` images | `392 / 84 / 85` |
| `1` | **Ultrasound** | `BUSI` | Screening Diagnosis | `780` | `780` images | `546 / 118 / 116` |
| `2` | **Histopathology** | `IDC` + `TCGA SVS` | Diagnosis + T-Stage | `344` | `301,627` tiles | `242 / 50 / 52` |
| `3` | **Breast MRI** | `TCGA-BRCA` | Pathologic T-Stage | `122` | `173,487` slices | `86 / 18 / 18` |
| `4` | **Clinical Biomarkers** | `WBCD` (`30` features) | FNA Diagnosis | `569` | `569` records | `398 / 86 / 85` |
| `5` | **EHR Clinical Record** | `BRCA` (`33`) / `TCGA` (`47` paired) | Survival + T-Stage | `334` | `334` records | `234 / 50 / 50` |
| `6` | **Genomic** | `GSE45827` (isolated) + `TCGA RNA_CNV` (`PCA-16`) | Diagnosis + T-Stage | `259` | `137` records (`122` paired) | `182 / 37 / 40` |

</details>

---

## Verified Model Performance

All metrics below are taken verbatim from [`outputs/final_experiments/master_results_table.csv`](outputs/final_experiments/master_results_table.csv) and [`outputs/final_experiments/evaluation/`](outputs/final_experiments/evaluation).

### Track B — Paired `TCGA-BRCA` 5-Fold Patient-Disjoint CV (`n = 122`, T1 vs T2+, Fold-Isolated `PCA-16`)

| Model | Parameters | Weight Size | CPU Mean / p95 (ms) | CV ROC-AUC (Mean ± SD) | CV F1 (Mean ± SD) | OOF ROC-AUC | OOF PR-AUC | Temp-Scaled ECE | Temp-Scaled Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Exp 2: ConcatFusionNet** *(Zero-Pad, No Dropout)* | `157,442` | `0.601 MB` | `1.242` / `3.021` | `0.5007 ± 0.1731` | `0.5803 ± 0.1607` | `0.4461` | `0.5619` | `0.1734` | `0.2723` |
| **Exp 3: LateFusionEnsemble** *(Active Expert Avg)* | `93,454` | `0.356 MB` | `2.534` / `3.388` | `0.5235 ± 0.1091` | `0.5608 ± 0.1190` | `0.5031` | `0.5872` | **`0.1209`** | **`0.2551`** |
| **Exp 4: MammoSense Proposed** *(Masked Attn + Dropout)* | **`85,638`** | **`0.327 MB`** | `1.579` / **`2.601`** | **`0.5701 ± 0.1027`** | **`0.6454 ± 0.0863`** | **`0.5286`** | **`0.6426`** | `0.1250` | `0.2615` |

### Key Verified Scientific Findings

| Evaluation Dimension | Exact Measured Result | Source Artifact |
| :--- | :--- | :--- |
| **Missing-Modality Retention (`Exp 5 & 6`)** | `drop_histopathology`: **`99.68%`** AUC retention (`0.5269`); `drop_ehr`: **`98.21%`** (`0.5192`); `drop_rna_cnv`: **`117.24%`** (`0.6197` AUC, `+0.0911` when noisy genomics dropped); `svs_plus_mri`: **`113.08%`** (`0.5978`) | [`missing_modality_ablations.csv`](outputs/final_experiments/evaluation/missing_modality_ablations.csv) |
| **Post-Hoc Temperature Scaling** | Reduced ECE from `0.3408` → **`0.1250`** (`-63.3%`), Brier from `0.3723` → **`0.2615`**, and NLL from `1.3665` → **`0.7203`** (`20` MC passes, mean $\sigma = 0.1194$) | [`calibration_uncertainty_summary.csv`](outputs/final_experiments/evaluation/calibration_uncertainty_summary.csv) |
| **XAI Attention Faithfulness** | Masking top modality ($w_{\max}$): mean $\|\Delta P\| =$ **`0.3049`** (`36.07%` flips) vs. masking lowest ($w_{\min}$): **`0.0115`** (`0.82%` flips) | [`faithfulness_ablation.csv`](outputs/final_experiments/evaluation/xai/faithfulness_ablation.csv) |
| **OOF Statistical Validation (`n = 122`)** | Proposed OOF ROC-AUC `0.5286` (`95%` CI `[0.4204, 0.6329]`), Accuracy `95%` CI `[0.4834, 0.6557]`, F1 `95%` CI `[0.5537, 0.7273]`; DeLong vs Concat: $\Delta\text{AUC}=+0.0825$ ($p=0.0958$) | [`statistical_validation.csv`](outputs/final_experiments/evaluation/statistical_validation.csv) |
| **BUSI Ultrasound Noise Stress Test (`n = 116`)** | Clean `0.7689` ROC-AUC degrades under severe Gaussian (`0.3`: `0.5833`), Salt & Pepper (`0.1`: `0.4501`), and Speckle (`0.35`: `0.5404`) corruptions | [`busi_ultrasound_noise.csv`](outputs/final_experiments/evaluation/busi_ultrasound_noise.csv) |

<details>
<summary><strong>View All Unimodal Screening &amp; Baseline Experts (Track A, from <code>master_results_table.csv</code>)</strong></summary>

| Unimodal Expert | Evaluation Cohort & Protocol | $n_{\text{eval}}$ | Accuracy | F1 Score | ROC-AUC | PR-AUC | Params |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clinical WBCD (30-feat MLP)** | Held-Out Test Split | `85` | `0.9412` | `0.9254` | **`0.9882`** | `0.9872` | `43,490` |
| **Histopathology IDC (CNN)** | Held-Out Test Split | `544` | `0.8070` | `0.8094` | **`0.8838`** | `0.8799` | `153,650` |
| **BUSI Ultrasound (CNN)** | Held-Out Test Split | `116` | `0.7845` | `0.5283` | **`0.7689`** | `0.5093` | `153,362` |
| **TCGA EHR-33 (Patient T-Stage)** | 5-Fold CV (`T1 vs T2+`) | `47` | `0.7021` | `0.7407` | **`0.7331`** | `0.7516` | `23,170` |
| **TCGA Breast MRI (Patient T-Stage)** | 5-Fold CV (`T1 vs T2+`) | `122` | `0.6557` | `0.7000` | **`0.6522`** | `0.7347` | `8,514` |
| **EHR BRCA (Survival MLP)** | Held-Out Test Split | `48` | `0.7500` | `0.5000` | `0.6125` | `0.2950` | `63,618` |
| **CBIS-DDSM Mammography (CNN)** | Held-Out Test Split | `135` | `0.5852` | `0.2000` | `0.5700` | `0.5491` | `153,362` |
| **TCGA Breast MRI (Slices CNN)** | Held-Out Test Split | `288` | `0.5556` | `0.6735` | `0.4808` | `0.6436` | `153,362` |
| **TCGA RNA_CNV-331** | 5-Fold CV (`T1 vs T2+`) | `122` | `0.5574` | `0.6087` | `0.4825` | `0.5590` | `68,034` |
| **TCGA Histopathology SVS** | 5-Fold CV (`T1 vs T2+`) | `115` | `0.5304` | `0.5970` | `0.4790` | `0.5909` | `8,514` |
| **Genomic GSE45827 (Isolated)** | Held-Out Test Split | `22` | `0.8636` | `0.9231` | **`1.0000`** | `1.0000` | `14,114,568` |

</details>

### Verified Scientific Figures

<table>
  <tr>
    <td align="center" width="50%">
      <strong>Missing-Modality AUC Retention (Exp 5 &amp; 6)</strong><br />
      <img src="outputs/final_experiments/evaluation/missing_modality_retention.png" alt="Missing-Modality Retention" />
    </td>
    <td align="center" width="50%">
      <strong>Temperature-Scaled Reliability Diagram</strong><br />
      <img src="outputs/final_experiments/evaluation/reliability_diagram.png" alt="Reliability Diagram" />
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>Learned Gated Attention Weights</strong><br />
      <img src="outputs/final_experiments/evaluation/xai/modality_attention_weights.png" alt="Modality Attention Weights" />
    </td>
    <td align="center" width="50%">
      <strong>BUSI Ultrasound Noise Robustness Curve</strong><br />
      <img src="outputs/final_experiments/evaluation/busi_ultrasound_noise.png" alt="BUSI Noise Curve" />
    </td>
  </tr>
</table>

<details>
<summary><strong>View Spatial Grad-CAM &amp; Tabular SHAP Galleries</strong></summary>

<table>
  <tr>
    <td align="center" width="25%"><strong>Mammography</strong><br /><img src="outputs/final_experiments/evaluation/xai/gradcam_mammography.png" alt="Mammography Grad-CAM" /></td>
    <td align="center" width="25%"><strong>Ultrasound</strong><br /><img src="outputs/final_experiments/evaluation/xai/gradcam_ultrasound.png" alt="Ultrasound Grad-CAM" /></td>
    <td align="center" width="25%"><strong>Histopathology</strong><br /><img src="outputs/final_experiments/evaluation/xai/gradcam_histopathology_idc.png" alt="Histopathology Grad-CAM" /></td>
    <td align="center" width="25%"><strong>Breast MRI</strong><br /><img src="outputs/final_experiments/evaluation/xai/gradcam_mri.png" alt="Breast MRI Grad-CAM" /></td>
  </tr>
</table>

<table>
  <tr>
    <td align="center" width="33%"><strong>WBCD Clinical SHAP</strong><br /><img src="outputs/final_experiments/evaluation/xai/shap_clinical_wbcd.png" alt="Clinical WBCD SHAP" /></td>
    <td align="center" width="33%"><strong>TCGA EHR SHAP</strong><br /><img src="outputs/final_experiments/evaluation/xai/shap_tcga_ehr.png" alt="TCGA EHR SHAP" /></td>
    <td align="center" width="33%"><strong>TCGA RNA_CNV SHAP</strong><br /><img src="outputs/final_experiments/evaluation/xai/shap_tcga_rna_cnv.png" alt="TCGA RNA_CNV SHAP" /></td>
  </tr>
</table>

</details>

---

## Enterprise SaaS Platform

MammoSense exposes two seamless clinical user journeys inside the same React 19 TypeScript application:

1. **Public Demo Experience, Sample Library & Guided Tour (`Patient A`–`Patient J`, Zero Sign-In Required):**
   Visit `/analyze?mode=sample` (opens the interactive Sample Case Modal) or `/demo-patients` (Read-Only Demo Patient Library), or click **Research Demo** in the navbar/footer to run `Patient G` immediately:
   - `Patient A` — Early Breast Cancer Screening (`Mammography + Ultrasound + WBCD`)
   - `Patient B` — Benign Lesion Screening (`Mammography + Ultrasound + WBCD`)
   - `Patient C` — High-Risk Invasive Staging (`4` Complete TCGA Modalities)
   - `Patient D` — Breast MRI Missing (`drop_mri` masked to `0.0%`)
   - `Patient E` — Histopathology Slide Missing (`drop_histopathology`, `99.68%` AUC retention)
   - `Patient F` — Genomic `RNA_CNV` Missing (`drop_rna_cnv`, `117.24%` AUC retention)
   - `Patient G` — Multi-Modality Incomplete Rescue (`5` masked slots + Tier 3 MC escalation — *Flagship Research Demo*)
   - `Patient H` — Missing Clinical & EHR Data (`drop_ehr`, `98.21%` AUC retention)
   - `Patient I` — Early Ultrasound & Cytology Triage (`Ultrasound + WBCD`, no mammography)
   - `Patient J` — Single-Modality MRI Fallback (`mri_only` stress test, `6` slots masked to `0.0%`)

   **Sample Walkthrough Workflow:**
   `Open App` → `Welcome Guided Tour (Step 1)` → `Choose Sample Case (Patient A–J)` → `One-Click Run Demo (POST /demo/run/{id})` → `Inspect Result, Grad-CAM & SHAP` → `Download 2-Page Synthetic Demo PDF` → `Explore Research Dashboard`

   **Live Deployment URLs:**
   - **Frontend Web App (Vercel):** `https://breast-cancer-multimodal-ai.vercel.app`
   - **Backend FastAPI (Render):** `https://mammosense-api.onrender.com` (Interactive Swagger: `/docs`)

   **Visual Showcase Placeholders (UI Screenshots & Walkthrough GIF):**
   - `![Screenshot Placeholder: Sample Case Selector Modal & 10-Patient Demo Library](docs/assets/demo_library_placeholder.png)` — *Interactive Patient A–J cards, search/filter & preview*
   - `![Screenshot Placeholder: Explainable AI Grad-CAM & SHAP View](docs/assets/xai_dashboard_placeholder.png)` — *Missing-modality 0% bar chart, Grad-CAM overlay & SHAP drivers*
   - `![GIF Placeholder: End-to-End One-Click Demo & PDF Export Flow](docs/assets/demo_walkthrough_placeholder.gif)` — *5-step Guided Tour → Run Demo → XAI → Demo PDF download*
2. **Enterprise Hospital SaaS Platform (`/workspace`, `/organization`, `/departments`, `/users`, `/roles`, `/audit`, `/patients`, `/cases`, `/analyze`, `/reports`):**
   - **Multi-Tenant Isolation:** Supports isolated Organizations/Hospitals (`organizations`), hospital Departments (`Radiology`, `Oncology`, `Pathology`, `Research`), and strict cross-tenant guards (`403 TENANT_ISOLATION_VIOLATION` verified).
   - **Healthcare Role System & Dynamic Permission Matrix:** Supports `super_admin`, `org_admin`, `admin`, `doctor`, `radiologist`, `researcher`, `nurse`, `demo_user`, and `guest` enforced server-side against granular permissions (`VIEW_PATIENT`, `CREATE_CASE`, `ASSIGN_CASE`, `RUN_PREDICTION`, `REVIEW_CASE`, `APPROVE_CASE`, `ADD_NOTES`, `MANAGE_USERS`, `VIEW_AUDIT_LOGS`, etc.).
   - **Clinical Collaboration Workflow:** Full case lifecycle (`NEW` → `ASSIGNED` → `AI_COMPLETED` → `UNDER_REVIEW` → `APPROVED` → `ARCHIVED`) with specialist assignment, structured versioned Clinical Notes, organization-private `@mention` discussion threads, notifications, chronological Case Timelines, and immutable Enterprise Audit Trails (`GET /audit/logs`). See [`docs/architecture/ENTERPRISE_ARCHITECTURE.md`](docs/architecture/ENTERPRISE_ARCHITECTURE.md).
   - **Security & Privacy:** Salted PBKDF2-HMAC-SHA256 (`310,000` iterations), HS256 JWT with server-side `revoked_tokens` invalidation, and memory-rendered 2-page PDF reports (raw scans are never written to disk).
   - **Dual-Perspective Explainability (`/explainability/:id`):** Toggle seamlessly between **For Clinicians** (plain-English dominant driver & action steps) and **For Researchers** (exact attention weights, logits, entropy, mutual information, and SHAP magnitudes).
3. **AI Clinical Assistant & Intelligent Reasoning Layer (`ResultPage` & `ExplainabilityPage`):**
   - **Purpose:** Bridges raw predictions and clinical workflow by dynamically synthesizing *why* a classification occurred, *how reliable* it is (`Grade A–D` trust scorecard combining AI confidence, MC stability, 7-modality completeness, and XAI grounding), *counter-evidence* (`"Why not the opposite prediction?"`), and missing-data improvement recommendations.
   - **Architecture:** `ClinicalAssistantService` (`backend/app/services/clinical_assistant_service.py`) runs statelessly over verified report/XAI JSON (strictly local with zero external transmission of raw patient data), exposed via RBAC-protected `/assistant/report/{report_id}` & `/assistant/chat/{report_id}` and Demo parity endpoints.
   - **Medical Safety Approach:** Guardrails block autonomous diagnosis or medication/treatment prescriptions, enforce strictly grounded numeric evidence, and attach the mandatory notice (`"AI-generated information is for clinical decision support only and does not replace professional medical judgement."`) to every response.
   - **Example Workflow:** Run Prediction or Demo Case → Inspect AI Clinical Summary & Structured Reasoning Card → Check Reliability Grade (`A–D`) & Missing Data Recommendation → Ask interactive follow-up questions in **"Ask AI About This Case"**.
4. **Publication-Grade Research Validation Dashboard & Dataset Explorer (`/research-dashboard` & `/dataset-explorer`):**
   - **Research Validation Workbench:** Interactive ROC Curves, Precision-Recall Curves, Threshold-Adjustable Confusion Matrices (`TP/FP/TN/FN`), Calibration Reliability Diagrams, 20-Pass MC Dropout Uncertainty Histograms, Missing-Modality Retention Sweeps (Exp 5–6), BUSI Ultrasound Noise Stress-Tests (Exp 7), XAI Faithfulness Checks, DeLong/McNemar Statistical Audits, and Phase 1–8 Milestone Evidence Cards — served live from `backend/app/services/research_service.py`.
   - **Anonymized Dataset Explorer:** Exposes locked cohort distributions across `2,685` clean patients (`477,815` samples, zero train/val/test overlaps, `k=1..7` modality pairing breakdown, and class balance tables) without leaking patient identifiers or image paths.
   - **Documentation & Dashboard Placeholders:** [`docs/RESEARCH_DOCUMENTATION.md`](docs/RESEARCH_DOCUMENTATION.md) &bull; `![Research Dashboard Placeholder](docs/assets/research_dashboard_placeholder.png)` &bull; `![Dataset Explorer Placeholder](docs/assets/dataset_explorer_placeholder.png)`.

---

## Advanced Explainable AI

MammoSense upgrades static explanations into **Interactive Explainable Clinical Intelligence** (`backend/app/services/counterfactual_service.py` + `/advanced-explainability/*`):

- **Counterfactual Explanation Engine (`GET /explainability/counterfactual/{report_id}`):** Executes real leave-one-out modality drops and SHAP-guided tabular perturbations against `Unified7ModalityFusionNet` + `TemperatureScaler` to identify the strongest alternative scenario, decision-boundary margin (`|p - 0.5|`), and potential prediction flips.
- **Live What-If Simulation Panel (`POST /explainability/simulation/{report_id}`):** Masks any active modality (`w_k = 0.0` via `-inf` logits) and/or adjusts clinical, EHR, or RNA-CNV feature measurements in real time using the exact PyTorch pipeline, displaying Before vs After risk probability, uncertainty (`mc_std`), and triage transitions.
- **Modality Contribution & Feature Importance Explorers (`GET /explainability/modality-impact/{report_id}`):** Clickable contribution bars revealing softmax attention weights and leave-one-out confidence sensitivity, paired with positive vs protective permutation SHAP driver bars.
- **Clinician Mode vs Researcher Mode & 6-Step Reasoning Timeline:** Switch seamlessly between jargon-free clinical narratives and raw telemetry (`attention_weight`, logits/calibration, MC Dropout variance, perturbation deltas).
- **Strict Model-Behaviour Safety Policy:** Outputs describe AI model behavior only and always display `"These explanations describe AI model behaviour and are not medical recommendations."`

```mermaid
flowchart LR
    A[Case / Demo Context] --> B[CounterfactualService]
    B --> C{Real PyTorch Simulation}
    C -->|Mask Modalities M_i=0| D[Unified7ModalityFusionNet]
    C -->|Re-encode Tabular Deltas| E[Clinical / EHR / RNA Encoders]
    E --> D
    D --> F[TemperatureScaler + 20-Pass MC Dropout]
    F --> G[Counterfactuals / What-If Deltas / LOO Impact]
    G --> H[Clinician View / Researcher Telemetry]
```

---

## Quickstart (Local Setup)

### Prerequisites
- **Python `3.11+`** (project configured for `>=3.10`, tested on `3.11.11`)
- **Node.js `20+`** & `npm`

### 1. Backend Setup

```bash
git clone https://github.com/lakshyasinghal08/BreastCancer-Multimodal-AI.git
cd BreastCancer-Multimodal-AI

python -m pip install --upgrade pip
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r backend/requirements.txt
pip install --no-deps --no-build-isolation -e .
```

Optional environment overrides: copy [`backend/.env.example`](backend/.env.example) to `backend/.env` and customize `MAMMOSENSE_JWT_SECRET`, `MAMMOSENSE_CORS_ORIGINS`, or `MAMMOSENSE_DATABASE_URL`.

Start the FastAPI backend (works from either repository root or `backend/`):

```bash
# Option A — From repository root:
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload

# Option B — From inside backend/:
cd backend && uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Frontend Setup

```bash
cd frontend
npm ci
cp .env.example .env.local   # Sets VITE_API_BASE_URL=http://127.0.0.1:8000
npm run dev                  # Opens at http://127.0.0.1:5173
```

---

## Testing & Verification

```bash
# 1. Full 84-test suite (data splits, pipeline, 7 experts, fusion, XAI, FastAPI Auth/RBAC/CRUD, enterprise SaaS, cloud readiness)
python -m unittest discover -s tests -v

# 2. Live Uvicorn end-to-end HTTP + inference smoke check
python -m backend.live_server_smoke

# 3. Frontend TypeScript + Vite production bundle build
npm --prefix frontend run build
```

---

## Deployment (Render + Vercel)

| Platform | Configuration File | Key Details |
| :--- | :--- | :--- |
| **Backend (Render)** | [`render.yaml`](render.yaml) | Root dir `.` · CPU PyTorch + `backend/requirements.txt` + `-e .` · Start: `uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT --proxy-headers --forwarded-allow-ips="*"` · Health path `/health` · Single-thread BLAS/OMP caps (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) |
| **Frontend (Vercel)** | [`frontend/vercel.json`](frontend/vercel.json), [`frontend/.env.production`](frontend/.env.production) | Root dir `frontend` · Framework `Vite` · Output `dist` · Excludes `/assets/*` from SPA rewrite, sets `no-cache, no-store, must-revalidate` on HTML routes + `immutable` 1-year cache on hashed chunks, and points `VITE_API_BASE_URL` to `https://mammosense-api.onrender.com` |

Deep deployment and PostgreSQL migration guides: [`docs/deployment/DEPLOYMENT_ARCHITECTURE.md`](docs/deployment/DEPLOYMENT_ARCHITECTURE.md) &bull; [`docs/deployment/DATABASE_DEPLOYMENT.md`](docs/deployment/DATABASE_DEPLOYMENT.md).

---

## API Reference

Interactive OpenAPI/Swagger documentation is served automatically at `/docs`, `/redoc`, and `/openapi.json`:

| Group | Endpoints | Auth | Purpose |
| :--- | :--- | :---: | :--- |
| **Discovery & Probes** | `GET /`, `GET /health`, `GET /ready`, `GET /system/status` | Public | Root metadata, fast health + DB/inference status, readiness check (`200`/`503`), memory & git telemetry |
| **Authentication** | `POST /auth/register`, `POST /auth/login`, `POST /auth/logout`, `GET /auth/me` | Public / Bearer | Account registration, JWT issuance, server-side JTI token revocation |
| **Patients** | `POST /patients`, `GET /patients`, `GET /patients/{patient_id}`, `DELETE /patients/{patient_id}` | Bearer | Workspace-scoped de-identified patient CRUD |
| **Cases & Dashboard** | `POST /cases`, `GET /cases`, `GET/PATCH/DELETE /cases/{case_id}`, `GET /workspace/summary` | Bearer | Case lifecycle management & workspace KPI aggregation |
| **Reports & XAI** | `GET /reports`, `GET /reports/{report_id}`, `GET /reports/{report_id}/pdf`, `GET /explainability/{report_id}` | Bearer | Stored inference summaries, reasoning narratives, and 2-page PDF download |
| **Live AI Inference** | `POST /predict` | Optional | Multimodal inference across 1–7 uploaded exams + live Grad-CAM & SHAP |
| **Sample Library & Demo** | `GET /demo/cases`, `GET /demo/cases/{id}`, `POST /demo/run/{id}`, `GET /demo/report/{id}`, `GET /demo/report/{id}/pdf`, `GET /demo/explainability/{id}`, `POST /demo/report/pdf` | Public (Read-Only) | 10 curated sample patients (`Patient A–J`), one-click live inference, explainability, & Demo PDF export |
| **AI Clinical Assistant** | `GET /assistant/report/{report_id}`, `POST /assistant/chat/{report_id}`, `GET /assistant/demo/{id}`, `POST /assistant/demo/chat/{id}` | Bearer RBAC / Demo Read-Only | Grounded clinical reasoning, `Grade A–D` reliability scorecard, counter-evidence, & safe Q&A |
| **Research Validation & Dataset** | `GET /research/metrics`, `GET /research/comparison`, `GET /research/ablation`, `GET /research/missing-modality`, `GET /research/dataset` | Public (Aggregated) | Interactive ROC/PR curves, confusion matrices, calibration bins, ablations, & anonymized dataset statistics |
| **Advanced Explainable AI & What-If** | `GET /explainability/counterfactual/{id}`, `POST /explainability/simulation/{id}`, `GET /explainability/modality-impact/{id}` | Bearer RBAC / Demo Read-Only | Real PyTorch counterfactual search, live missing-modality/feature simulation, & modality sensitivity |
| **API v1 & v2 Governance** | `GET /version`, `GET /capabilities`, `/api/v1/*`, `/api/v2/*` | Public | Versioned API prefixes (`X-API-Version`) preserving root backwards compatibility |
| **System Health & MLOps** | `GET /system/status`, `GET /mlops/registry`, `POST /mlops/switch-preview` | Public / Admin | Live CPU, RSS memory, storage GB, queue depth, SHA-256 checkpoint hashes & promotion checks |
| **Monitoring, Admin & Logs** | `GET /monitoring/metrics`, `GET /admin/overview`, `GET /admin/export`, `GET /logs` | Auth / Admin RBAC | Real usage buckets, failure rate, operator/role governance, CSV statistics export & trace logs |
| **Enterprise Multi-Tenancy** | `POST/GET /organizations`, `PATCH /organizations/{id}`, `POST/GET/DELETE /departments`, `POST /departments/{id}/members`, `GET /users`, `POST /users/invite` | Bearer / Org RBAC | Isolated hospital management, departments, staff invitations & org-scoped directory |
| **RBAC Permissions & Workspace** | `GET /permissions`, `POST /permissions/update`, `GET /workspace/enterprise`, `GET /notifications`, `POST /notifications/{id}/read` | Bearer / Admin RBAC | Dynamic granular permission matrix, role workspace queues & collaboration alerts |
| **Workflow, Notes & Audit** | `POST /cases/{id}/assign`, `POST /cases/{id}/review`, `POST/GET /cases/{id}/notes`, `POST/GET /cases/{id}/comments`, `GET /cases/{id}/timeline`, `GET /audit/logs` | Bearer / Case & Org RBAC | Specialist assignment, 7-stage clinical review, structured notes, `@mention` threads, timelines & audit trail |
| **Models & Benchmarks** | `GET /models`, `GET /benchmarks`, `GET /presets/{preset_id}` | Public | Verified checkpoint inventory, frozen evaluation CSVs, and held-out test presets |

---

## Repository Structure

```text
BreastCancer-Multimodal-AI/
├── backend/                     # FastAPI CDSS SaaS API, auth, SQLite WAL & PDF report service
│   ├── app/
│   │   ├── api/routes/          # System, auth, patients, cases, reports, demo, presets, inference
│   │   ├── auth/                # PBKDF2 password hashing, PyJWT, RBAC dependencies
│   │   ├── core/                # Config, exceptions, structured logging, pre-flight startup validation
│   │   ├── database/            # Connection pooling, migrations, parameterized repositories
│   │   ├── demo/                # Read-only sample data catalog (Patients A–J), repository & cached live runner
│   │   ├── schemas/             # Typed Pydantic v2 request/response contracts
│   │   ├── services/            # CDSSInferenceService, DemoService, ClinicalAssistantService, PDF generator, artifacts
│   │   └── ...
│   ├── artifacts/               # Lightweight pre-fitted scalers & held-out demo presets for cloud boot
│   └── requirements.txt
├── frontend/                    # React 19 + TypeScript + Vite Clinical SaaS application
│   ├── src/
│   │   ├── components/          # Navbar, Footer, SampleCaseModal, GuidedTour, clinical-assistant/*, ErrorBoundary, XAI panels
│   │   ├── hooks/               # useAuth, useResearchDemo, useHealthStatus, useToast
│   │   ├── pages/               # 15 lazyWithRetry routes (+ DemoPatientsPage, Analyze, Results, Explainability...)
│   │   ├── services/            # Typed fetch wrapper with cold-start retries, auth headers & PDF export
│   │   └── utils/               # Env resolution guard, lazyWithRetry, validators, formatters
│   ├── .env.production
│   └── vercel.json
├── src/                         # Frozen ML research framework (data, models, fusion, XAI, calibration)
├── configs/                     # YAML pipeline, model, training, and XAI configs
├── outputs/final_experiments/   # Frozen verified checkpoints, evaluation CSVs & scientific plots
├── tests/                       # 84-test automated verification suite
├── docs/                        # API, architecture, model cards, deployment, reproducibility & docs/research/ IEEE package
├── BreastCancer_Multimodal_AI_Master.ipynb
├── CITATION.cff
├── LICENSE
├── pyproject.toml
└── render.yaml
```

---

## Known Limitations, FAQ & Roadmap

### Frequently Asked Questions (FAQ)
- **Can I test live PyTorch inference without uploading private DICOM/PNG scans?** Yes. Visit `/analyze?mode=sample` or `/demo-patients` to run any of the `10` synthetic clinical personas (`Patient A`–`Patient J`) backed by real held-out test split records.
- **How does MammoSense avoid fabricating predictions when MRI or EHR is missing?** `Unified7ModalityFusionNet` applies `-inf` logit masking before softmax wherever the 7-bit binary availability mask $M_k = 0$, mathematically enforcing $w_k = 0.0$ without zero-padding distortion.
- **Are clinical predictions standalone diagnoses?** No. Every prediction, uncertainty check, counterfactual, and clinical assistant response explicitly defers clinical decisions to qualified physicians.

### Known Limitations & Roadmap
1. **Paired Sample Size (`N = 122`):** Overlapping real multimodal modalities (`k = 2..4`) occur only within `TCGA-BRCA`, constraining statistical power on subgroup DeLong comparisons.
2. **Ultrasound Noise Sensitivity (`n = 116`):** Clean `BUSI` achieves `0.7689` ROC-AUC, while heavy synthetic Gaussian/Salt & Pepper/Speckle corruptions lower sensitivity and trigger clinician escalation.
3. **Backup & Disaster Recovery:** Documented WAL SQLite online backups, PostgreSQL `pg_dump`, SHA-256 MLOps verification, and RTO/RPO procedures live in [`docs/operations/BACKUP_AND_RECOVERY.md`](docs/operations/BACKUP_AND_RECOVERY.md).
4. **Roadmap:** Multi-institutional prospective federated validation (`N > 500`), managed PostgreSQL + encrypted object archival for audit snapshots, speckle-aware ultrasound augmentation, and DICOM/HL7 FHIR adapters.

---

## IEEE Research Publication

**IEEE Manuscript Status:** **Publication Package Complete & Independently Audited (`[1]`–`[19]` Sequential Citations, 13 Vector/300-DPI Figures, 12 Markdown & LaTeX Tables)**

### Research Highlights
- **Leak-Free Two-Track Consolidation:** Harmonizes `2,685` clean patients (`477,815` clean records; collision `8913` prevented; `train∩val = train∩test = val∩test = 0`), strictly separating naturally paired `TCGA-BRCA` (`n = 122`, $k \in \{2,3,4\}$) from standalone Track B clinical cohorts (`k = 1`).
- **Detached Lightweight Fusion (`Unified7ModalityFusionNet`):** `85,638` core parameters (`0.327 MB`), `0.4356 MFLOPs`, and `1.579 ms` mean CPU latency (`2.601 ms` p95) on an Intel CPU host—over `160×` smaller than the isolated `GSE45827` microarray encoder (`14.11M` params).
- **Mathematically Verified Masking & Fold-Isolated PCA-16:** `-inf` logit masking enforces $w_{\text{absent}} = 0.0$ verbatim across all missing modalities (`75` absent EHR, `7` absent histopathology), lifting 5-fold TCGA CV ROC-AUC from `0.4962 ± 0.0629` (`raw_331`) to `0.5701 ± 0.1027` (`OOF AUC 0.5286`, `PR-AUC 0.6426`, `F1 0.6443`) while disclosing non-significant DeLong tests (`p = 0.0958` vs Concat, `p = 0.5476` vs LateFusion at `n = 122`).
- **Calibration & Causal XAI Faithfulness:** Validation-fit temperature scaling lowers OOF ECE by `63.3%` (`0.3408` → `0.1250`), 20-pass MC dropout routes `46.72%` of uncertain cases to Tier 3 escalation, and drop-one perturbation confirms `26.5×` sensitivity for top-weighted slots (`36.07%` vs `0.82%` decision flips).

### IEEE Publication Artifacts (`docs/research/`)
- **Complete IEEE Paper Draft:** [`docs/research/IEEE_MANUSCRIPT.md`](docs/research/IEEE_MANUSCRIPT.md)
- **Claim Validation Matrix (`Claim → Evidence → Experiment → Result`):** [`docs/research/CLAIM_VALIDATION_MATRIX.md`](docs/research/CLAIM_VALIDATION_MATRIX.md)
- **Experimental & Statistical Validation Reports:** [`docs/research/EXPERIMENTAL_VALIDATION_REPORT.md`](docs/research/EXPERIMENTAL_VALIDATION_REPORT.md) &bull; [`docs/research/STATISTICAL_VALIDATION_REPORT.md`](docs/research/STATISTICAL_VALIDATION_REPORT.md)
- **12 Publication Tables (Markdown & LaTeX):** [`docs/research/tables/PUBLICATION_TABLES.md`](docs/research/tables/PUBLICATION_TABLES.md) &bull; [`docs/research/tables/publication_tables.tex`](docs/research/tables/publication_tables.tex)
- **Peer-Review Audit, Reproducibility & Checklists:** [`docs/research/IEEE_REVIEWER_AUDIT.md`](docs/research/IEEE_REVIEWER_AUDIT.md) &bull; [`docs/research/REPRODUCIBILITY_PACKAGE.md`](docs/research/REPRODUCIBILITY_PACKAGE.md) &bull; [`docs/research/PUBLICATION_AND_REVIEWER_CHECKLIST.md`](docs/research/PUBLICATION_AND_REVIEWER_CHECKLIST.md)

### Selected Publication Figures (`docs/research/figures/`, Vector SVG + 300-DPI PNG)

<table>
  <tr>
    <td align="center" width="50%">
      <strong>Fig. 1 — System &amp; CDSS Architecture</strong><br />
      <img src="docs/research/figures/fig01_system_architecture.png" alt="System Architecture" />
    </td>
    <td align="center" width="50%">
      <strong>Fig. 2 — Masked Gated Attention Core</strong><br />
      <img src="docs/research/figures/fig02_fusion_architecture.png" alt="Fusion Architecture" />
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>Fig. 6 — Track A &amp; Track B ROC / PR Curves</strong><br />
      <img src="docs/research/figures/fig06_roc_and_pr_curves.png" alt="ROC and PR Curves" />
    </td>
    <td align="center" width="50%">
      <strong>Fig. 12 — Attention, Faithfulness &amp; SHAP XAI</strong><br />
      <img src="docs/research/figures/fig12_xai_attention_faithfulness_shap.png" alt="Multimodal XAI Suite" />
    </td>
  </tr>
</table>

---

## Contributors, Acknowledgements & License

- **Lead Architect & Research Author:** **Lakshya Singhal** ([GitHub](https://github.com/lakshyasinghal08/BreastCancer-Multimodal-AI))
- **Acknowledgements:** Open-access research cohorts including TCGA-BRCA, CBIS-DDSM, BUSI, Kaggle IDC Histopathology, Wisconsin Diagnostic Breast Cancer (WBCD), and NCBI GEO `GSE45827`.
- **License:** Released under the [MIT License](LICENSE). See [`CITATION.cff`](CITATION.cff) or cite:

```bibtex
@article{mammosense2026,
  title   = {Multimodal Deep Learning for Breast Cancer Diagnosis, Staging, and Risk Stratification Across Seven Clinical Modalities},
  author  = {Multimodal Breast Cancer AI Collaborative Research Consortium},
  year    = {2026},
  note    = {MammoSense Clinical Decision Support System Framework}
}
```
