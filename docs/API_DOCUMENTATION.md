# MammoSense CDSS REST API Documentation

Base URL (local development): `http://127.0.0.1:8000`
Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

All error responses follow a unified schema (`ErrorResponse`):
```json
{
  "detail": "Human-readable error description",
  "error_code": "VALIDATION_ERROR",
  "status_code": 422,
  "path": "/predict",
  "request_id": "a1b2c3d4e5f6",
  "timestamp": "2026-12-27T06:40:00+00:00"
}
```
Every HTTP response includes `X-Request-ID`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy` headers; protected clinical/auth endpoints additionally return `Cache-Control: no-store, max-age=0`.

---

## Authentication & RBAC Endpoints

### `POST /auth/register`
Registers a new operator (`doctor`, `researcher`, or `admin`) with salted PBKDF2-HMAC-SHA256 (`310,000` iterations) and returns a signed HS256 JWT token + `UserPublic`.

### `POST /auth/login`
Authenticates email/password and returns `{ access_token, token_type: "bearer", expires_in, user }`. Returns `401 INVALID_CREDENTIALS` on mismatch.

### `POST /auth/logout`
Authenticated endpoint acknowledging sign-out (`200 OK`).

### `GET /auth/me`
Protected route returning the active authenticated operator profile (`Authorization: Bearer <token>`).

---

## Patient Management, Clinical Cases & Report History (Protected)

Requires `Authorization: Bearer <token>` for roles `doctor`, `researcher`, or `admin`. Records are scoped to `created_by` (Admins can inspect all records).

### Patients (`/patients`)
- `POST /patients`: Registers a unique de-identified patient (`patient_identifier`, optional `notes`; returns `409` on duplicate).
- `GET /patients`: Lists registered patients with optional `?search=` filtering and `case_count`.
- `GET /patients/{patient_id}`: Returns patient metadata and linked clinical cases.
- `DELETE /patients/{patient_id}`: Deletes a patient and cascades all linked cases and diagnostic reports.

### Cases & Reports (`/cases`, `/reports`)
- `POST /cases`: Creates a `ClinicalCase` attached to `patient_id` or `patient_identifier` (`status="created"`).
- `GET /cases`: Lists stored clinical cases with `?search=`, `?status=`, `?task_type=`, and `?patient_id=` filters.
- `GET /cases/{case_id}`: Retrieves case metadata and linked `DiagnosticReport` records (`403` if not owner/admin, `404` if missing).
- `PATCH /cases/{case_id}`: Updates case status (`created` | `analyzed` | `reviewed` | `archived`), `task_type`, `available_modalities`, or `notes`.
- `DELETE /cases/{case_id}`: Deletes a case and cascades its diagnostic reports.
- `GET /reports`: Lists stored diagnostic reports with `?search=`, `?task_type=`, and `?triage_tier=` filters.
- `GET /reports/{report_id}`: Retrieves a persisted `DiagnosticReportDetail` including `missing_modalities`, `model_version`, `latency_ms`, and privacy-safe `result_summary` (raw uploaded patient images are **never** stored permanently).
- `GET /explainability/{report_id}`: Returns structured clinical reasoning (`dominant_modality`, `human_explanation`, `modality_breakdown`, `tabular_attributions`, `visual_xai_modalities`).
- `GET /reports/{report_id}/pdf`: Streams a 2-page downloadable clinical PDF report (`application/pdf`) containing patient/case metadata, prediction, confidence, MC uncertainty, missing-modality chart, SHAP drivers, governance metadata, and safety/research disclaimers.
- `GET /workspace/summary`: Returns real persisted counts (`today_*`, total patients/cases/reports), triage & prediction breakdowns, recent patients/cases/reports, active model version, and SQLite status.

---

## AI Inference & Benchmark Endpoints

### `GET /health`
Returns server status, active `Unified7ModalityFusionNet` checkpoint identity, parameter counts (`85,638` core / `742,864` detached extractors), `gse45827_excluded: true`, CPU profiling summary, and zero-leakage split verification.

### `GET /models`
Lists verified checkpoints (`final_proposed_7mod.pt`, baseline fusion networks, dual-modal pairs, and unimodal experts) with file sizes and real metrics from `outputs/final_experiments/master_results_table.csv`.

### `GET /benchmarks`
Serves verified research CSV tables (`master_results_table`, `missing_modality_ablations`, `busi_ultrasound_noise`, `efficiency_profiling`, `calibration_uncertainty_summary`, `faithfulness_ablation`, `statistical_validation`) as sanitized JSON records.

### Research Validation & Anonymized Dataset Explorer (`/research/*`)
All `/research/*` endpoints read strictly from frozen Phase 1–6 checkpoints/CSVs/parquets under `outputs/final_experiments/` with zero synthetic/fabricated numbers:
- `GET /research/metrics?threshold=0.5`: Returns overall TCGA-122 OOF KPIs, ROC & PR curves (`curve_models`), thresholded confusion matrices (`tp/fp/tn/fn`), calibration reliability bins (`raw` vs `temperature-scaled`), 20-pass MC Dropout uncertainty & 3-tier clinical triage distributions, XAI faithfulness/attention-mask proofs, DeLong/McNemar statistics, Phase 1–8 timeline, and publication evidence cards.
- `GET /research/comparison`: Returns multimodal comparison rows, unimodal benchmark summary rows, detached computational efficiency profiling (`Params M`, `Weight MB`, `CPU mean/p95 ms`, explicit `N/A (CPU-only host)` GPU status), and model highlights.
- `GET /research/ablation`: Returns fold-isolated RNA PCA-16 vs Raw-331 ablation, fusion architecture comparison, XAI faithfulness perturbation delta, calibration ECE/Brier/NLL reductions, and BUSI ultrasound noise stress-tests (`n=116`).
- `GET /research/missing-modality`: Returns Exp 5 single-modality drop and Exp 6 multi-missing/unimodal fallback sweeps with exact AUC & F1 retention percentages.
- `GET /research/dataset`: Returns strictly anonymized cohort totals (`2,685` clean patients, `477,815` samples, zero train/val/test overlaps, `k=1..7` modality pairing counts, and cohort class distributions — zero patient IDs or PHI).

### `GET /presets/{preset_id}`
Loads held-out local test-split modality inputs (`tcga_complete`, `tcga_missing`, `screening_multimodal`, `screening_benign`).

### Public Sample Data & Demo Workflow (`/demo/*` — Zero Database Persistence)
All `/demo/*` endpoints are strictly read-only, require no authentication, never write to SQLite tables, and carry the safety notice `"Synthetic Demo Data - Not For Clinical Use"`:
- `GET /demo/cases`: Lists all `10` synthetic sample clinical cases (`Patient A`–`Patient J`) with optional `?search=`, `?task_type=`, and `?difficulty=` filters.
- `GET /demo/cases/{demo_case_id}`: Loads sample patient demographics, notes, and held-out modality inputs (`images`, `clinical_data`, `ehr_data`, `rna_cnv_data`).
- `POST /demo/run/{demo_case_id}`: Executes the full live `CDSSInferenceService.predict(...)` PyTorch pipeline directly on the case inputs (zero duplicated inference code) and returns `DemoRunResponse`.
- `GET /demo/report/{demo_case_id}`: Returns structured `DemoReportResponse` (prediction, calibrated probability, MC uncertainty, triage recommendation, missing modalities).
- `GET /demo/report/{demo_case_id}/pdf`: Streams a 2-page downloadable Demo PDF evaluation report directly by `demo_case_id`.
- `GET /demo/explainability/{demo_case_id}`: Returns multi-level XAI (`modality_breakdown`, `gradcam_overlays`, `tabular_attributions`, `human_explanation`, `missing_modality_explanation`).
- `POST /demo/report/pdf`: Streams a 2-page Demo PDF directly from a client-supplied `PredictResponse`.

### AI Clinical Assistant & Grounded Reasoning (`/assistant/*`)
All persisted report assistant endpoints enforce Bearer JWT + owner/admin RBAC (`doctor`, `researcher`, `admin`), never fabricate external medical claims, block autonomous treatment/prescription advice, and include the mandatory safety notice: `"AI-generated information is for clinical decision support only and does not replace professional medical judgement."`
- `GET /assistant/report/{report_id}` *(Protected — Owner/Admin RBAC)*: Returns `ClinicalAssistantReportResponse` (`prediction_summary`, `clinical_reasoning`, `evidence`, `confidence_analysis` with `Grade A–D`, `missing_information`, `counter_evidence_explanation`, `review_points`, `assistant_narrative`, `safety_notice`).
- `POST /assistant/chat/{report_id}` *(Protected — Owner/Admin RBAC)*: Accepts `{ "question": "..." }` and returns `AssistantChatResponse` (`answer`, `supporting_evidence`, `context_scope`, `safety_blocked`, `safety_notice`) strictly grounded in the saved report.
- `GET /assistant/demo/{demo_case_id}` & `POST /assistant/demo/chat/{demo_case_id}` *(Public Read-Only)*: Parity endpoints serving transient AI Clinical Assistant reasoning and grounded Q&A for showcase patients without touching SQLite.

### `POST /predict`
Runs live missing-modality-resilient multimodal inference (`multipart/form-data`):
- **Form Fields:** `task_type` (`diagnosis` | `t_stage` | `survival`), optional `case_id`, optional `patient_identifier`, image uploads (`mammography_file`, `ultrasound_file`, `histopathology_file`, `mri_file`), and tabular strings (`clinical_data`, `ehr_data`, `rna_cnv_data`).
- When called with a valid Bearer token, automatically stores a real `DiagnosticReport` linked to `case_id` (or creates a session `ClinicalCase`) and returns `case_id` and `report_id` inside `PredictResponse`.
