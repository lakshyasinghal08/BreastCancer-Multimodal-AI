# MammoSense Research Validation & Analytics Documentation

## 1. Overview & Scientific Integrity Policy
The Phase 8 Research Validation Dashboard (`/research-dashboard`) and Dataset Explorer (`/dataset-explorer`) convert frozen Phase 1–6 model artifacts, out-of-fold (OOF) predictions, and CSV benchmarks under `outputs/final_experiments/` into interactive, publication-grade analytics.

Strict guarantees enforced across every endpoint and chart:
- **Zero Fabrication:** No simulated metrics, interpolated curves, or hardcoded clinical claims.
- **Explicit Unavailability:** Hardware-absent metrics such as GPU latency are served verbatim as `"N/A (CPU-only host)"` from `evaluation/efficiency_profiling.csv`.
- **Zero PHI Exposure:** `/research/dataset` exposes only aggregate patient counts, split totals, modality availability percentages, and class balances — zero patient barcodes (`TCGA-*` patient IDs, `CLIN_*` IDs), raw feature rows, or file paths.
- **Immutable ML Pipeline:** Training weights, checkpoints, datasets, and `/predict` inference logic remain completely untouched.

---

## 2. Backend Research Architecture (`backend/app/services/research_service.py`)

### Data Sources Consumed
| Endpoint | Source Files Under `outputs/final_experiments/` |
| :--- | :--- |
| `GET /research/metrics` | `multimodal/multimodal_comparison.csv`, `multimodal/cv_predictions.parquet`, `unimodal/unimodal_summary.csv`, `unimodal/*/test_predictions.parquet`, `unimodal/*/oof_predictions.parquet`, `evaluation/calibration_uncertainty_summary.csv`, `evaluation/clinical_triage_summary.csv`, `evaluation/xai/faithfulness_ablation.csv`, `evaluation/xai/modality_attention_weights.csv`, `evaluation/statistical_validation.csv`, `evaluation/efficiency_profiling.csv`, `phase1_audit_report.json` |
| `GET /research/comparison` | `multimodal/multimodal_comparison.csv`, `unimodal/unimodal_summary.csv`, `evaluation/efficiency_profiling.csv` |
| `GET /research/ablation` | `multimodal/rna_pca16_ablation.csv`, `multimodal/multimodal_comparison.csv`, `evaluation/xai/faithfulness_ablation.csv`, `evaluation/calibration_uncertainty_summary.csv`, `evaluation/busi_ultrasound_noise.csv` |
| `GET /research/missing-modality` | `evaluation/missing_modality_ablations.csv` |
| `GET /research/dataset` | `phase1_manifest_summary.csv`, `phase1_audit_report.json`, and label-count aggregation across cohort prediction parquets |

### Deterministic Computations
- **ROC & Precision-Recall Curves:** Exact step-wise TPR/FPR and precision/recall arrays with trapezoidal ROC-AUC and Average Precision computed cleanly via NumPy before adaptive downsampling (`max_points=90`) for responsive SVG rendering.
- **Interactive Thresholded Confusion Matrices:** Precomputed `TP`, `FP`, `TN`, `FN`, accuracy, precision, recall/sensitivity, specificity, and F1 across operating thresholds (`0.30` to `0.70`, plus custom `?threshold=` query support).
- **Calibration & Uncertainty Distributions:** 10-bin empirical vs predicted reliability curves comparing uncalibrated (`proposed_prob_raw`) and val-fit temperature-scaled (`proposed_prob_calibrated`) probabilities alongside 20-pass MC Dropout std histograms (`mc_std`).
- **Missing-Artifact Error Handling:** Missing files return structured `503 RESEARCH_ARTIFACT_UNAVAILABLE` responses (`ErrorResponse` contract) rather than silent fallback values.

---

## 3. Frontend Visualization Components (`frontend/src/components/research/`)
| Component | Visualized Content |
| :--- | :--- |
| `MetricCard.tsx` (`ResearchMetricTile`) | Core KPI summary cards (OOF ROC-AUC, F1, Accuracy, Sensitivity/Precision, Calibrated ECE, Detached CPU Latency) with delta badges vs ConcatFusionNet |
| `ROCChart.tsx` | Interactive dual SVG ROC Curve + Precision-Recall Curve supporting multi-model TCGA overlay, unimodal selector, and point-level threshold hover tooltips |
| `ConfusionMatrix.tsx` | Interactive 2x2 TP/FP/TN/FN heatmap grid with model switcher and live decision-threshold slider (`0.30`–`0.70`) |
| `ComparisonTable.tsx` | Multimodal fusion comparison, Track A/B unimodal screening table, and detached efficiency profiling bars |
| `AblationChart.tsx` | Fold-isolated RNA PCA-16 vs Raw-331 ablation, Temperature Scaling ECE/Brier reductions, XAI faithfulness (`w_max` vs `w_min`), Exp 5–6 missing-modality retention, and Exp 7 BUSI ultrasound noise stress-tests |
| `CalibrationChart.tsx` | Empirical Reliability Diagram (Uncalibrated vs Temperature Scaled), Confidence Histogram, 20-pass MC Dropout uncertainty stack, and 3-tier clinical triage summary |
| `DatasetExplorer.tsx` | Locked 2,685-patient audit, zero-overlap split badge, 7-modality availability bars, `k=1..7` cardinality distribution, and cohort class distributions |
| `EvidenceCard.tsx` (`EvidenceCardSection`) | Phase 1–8 engineering timeline, Gap -> Method -> Experiment -> Evidence publication cards, `w_absent == 0.0` verification, and DeLong/McNemar test tables |

---

## 4. Automated Test Coverage
Run unit and API contract tests via:
```bash
python -m unittest tests/test_research_dashboard.py tests/test_advanced_explainability.py -v
```
Tests validate:
1. All 5 `/research/*` HTTP `200` contracts, finite numeric outputs, curve bounds, and DeLong/McNemar consistency.
2. Strict zero-PHI privacy compliance in `/research/dataset` (asserting zero individual barcodes, `CLIN_*` IDs, or disk paths).
3. Structured `503 RESEARCH_ARTIFACT_UNAVAILABLE` error handling when an artifact directory is incomplete.
4. Presence of frontend TypeScript contracts, API functions, modular research components, and `/research-dashboard` + `/dataset-explorer` routes.

---

## 5. Phase 9: Advanced Explainable AI, Counterfactual Framework & What-If Simulation

### Explainability Methodology
MammoSense moves beyond post-hoc static explanations to interactive, perturbation-verified model introspection (`backend/app/services/counterfactual_service.py` + `CDSSInferenceService.simulate_from_snapshot`):
- **Multi-Level Grounding:** Combines spatial vision attribution (Grad-CAM & Grad-CAM++), coalition-level SHAP attributions (`tabular_attributions`), exact softmax gating (`M_i` -> `-inf` masking), and 20-pass MC Dropout epistemic uncertainty (`mc_std`).
- **6-Stage Reasoning Timeline:** Tracks execution across `Input Data` -> `Feature Extraction` -> `Multimodal Fusion` -> `Attention Weighting` -> `Prediction` -> `Explainability`.

### Counterfactual Framework (`GET /explainability/counterfactual/{report_id}`)
- Runs **real forward passes** of the frozen `Unified7ModalityFusionNet` over leave-one-out modality subsets and SHAP-guided tabular shifts toward training-cohort background distributions (`clin_bg`, `ehr_*_bg`, neutral PCA coordinates).
- Reports boundary distance `|p - 0.5|`, `confidence_change`, `flips_prediction`, and ranked `important_factors[]` rather than heuristic or hardcoded counterfactual strings.

### What-If Simulation Approach (`POST /explainability/simulation/{report_id}`)
- Zeroes and masks any omitted modalities (`mask_flags[idx] = False`, `tokens_7[0, idx] = 0.0`) and re-encodes modified tabular variables through frozen `clinical_expert`, `ehr_expert`, and `rna_scaler`/`pca_components` transforms prior to `Unified7ModalityFusionNet`, `TemperatureScaler`, and `compute_mc_dropout_uncertainty`.
- Persisted clinical reports capture a compact, non-reversible latent `simulation_snapshot` inside SQLite (never storing raw images), while synthetic demo cases execute directly against held-out inputs.

### Limitations & Safety Boundaries
- Counterfactual tabular probes operate on supplied tabular biomarkers/PCA coordinates; for purely unimodal imaging cases, image pixel synthesis is intentionally omitted to avoid hallucinated synthetic medical images.
- Every endpoint and UI panel strictly enforces non-prescriptive behavior: `"These explanations describe AI model behaviour and are not medical recommendations."`

