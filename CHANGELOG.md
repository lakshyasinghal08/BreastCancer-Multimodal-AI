# Changelog

All notable verified milestones for **MammoSense** (Missing-Modality-Resilient, Lightweight & Explainable Multimodal Breast Cancer CDSS) are documented here. Every quantitative benchmark below originates directly from locked local cohorts (`datasets/`) and frozen artifacts (`outputs/final_experiments/`).

---

## [1.1.0] - 2026-12-30 - Cloud Deployment Hardening, SaaS Security & Repository Release

### Added
- **Authentication Security:** Unique `jti` claims in HS256 JWTs backed by persistent `revoked_tokens` SQLite table so `POST /auth/logout` revokes active sessions server-side (`401 TOKEN_REVOKED`).
- **API Protection & Performance:** Thread-safe sliding-window rate limiter (`MAMMOSENSE_RATE_LIMIT_PER_MIN`, `429 RATE_LIMIT_EXCEEDED`), `GZipMiddleware` response compression, HTTPS `Strict-Transport-Security`, and `INFO`-level `X-Request-ID` HTTP logging.
- **Enterprise Demo Showcase:** Public 7-patient Sample Dataset Library (`DemoService`, `Patient A`–`Patient G`, tagged `Synthetic Demo Data - Not For Clinical Use`) and watermarked 2-page PDF evaluation export (`POST /demo/report/pdf`).
- **Production Monitoring & Cloud Portability:** `GET /system/status` telemetry endpoint, `/system-status` UI monitor, `/results` and `/explainability` route aliases, React vendor chunk splitting (`vite.config.ts`), non-PHI runtime scalers in `backend/artifacts/`, and complete `render.yaml` / `Dockerfile` / `frontend/vercel.json` cloud deployment blueprints.
- **GitHub Maintenance & Release Packaging:** Excluded unpushed `4.6 GB` `outputs/cache/` blobs and `.tsbuildinfo` from version control via `.gitignore`, added GitHub issue/PR templates, and verified `CHANGELOG.md` / `README.md` alignment.

---

## [1.0.0] - 2026-12-26 - Verified 7-Modality Research Pipeline & Clinical SaaS MVP

### Added
- **Phase 1 (Data Audit & Zero-Leakage Splits):** Audited `2,685` unique clean patients across 7 clinical modalities (`1,890` train / `404` val / `405` test; `0` cross-split overlaps), enforced collision-free patient namespacing (preventing numeric ID collision `8913`), and preserved `122` paired `TCGA-BRCA` patients (`k = 2..4` active modalities).
- **Phase 2 (Detached Lightweight Encoders & Fold-Isolated PCA-16):** Detached the `53.84 MB` (`14.11M`-param) `GSE45827` unimodal microarray network from fusion and compressed `TCGA RNA_CNV-331` inside each fold via `PCA(16)`.
- **Phase 3 (Missing-Modality-Resilient Core):** Trained and exported `Unified7ModalityFusionNet` (`final_proposed_7mod.pt`, `85,638` params, `0.327 MB`, `1.579 ms` mean CPU latency) with `MaskedAdaptiveGatedAttention`, Stochastic Modality Dropout, and decoupled linear heads (`diagnosis`, `t_stage`, `survival`). Achieved `0.5701 ± 0.1027` 5-fold CV ROC-AUC (`0.5286` OOF ROC-AUC vs `0.4461` `ConcatFusionNet`).
- **Phase 4 & 5 (XAI, Faithfulness, Calibration & Noise Curves):** Verified `max_weight_when_absent == 0.0`, ablation faithfulness (`|ΔP| = 0.3049` when masking `w_max` vs `0.0115` when masking `w_min`), Temperature Scaling calibration (`ECE 0.3408 -> 0.1250`), `20`-pass MC Dropout 3-tier clinical triage, Grad-CAM/Grad-CAM++, permutation SHAP, and BUSI noise sensitivity curves (`n = 116`).
- **Clinical SaaS Web Platform:** Implemented FastAPI + SQLite WAL backend (`auth`, `patients`, `cases`, `reports`, `/predict`, `/models`, `/benchmarks`, PDF export) and React 19 + TypeScript frontend.
