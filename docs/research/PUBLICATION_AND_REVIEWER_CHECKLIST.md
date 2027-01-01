# Publication & Reviewer Compliance Checklists (Modules 10 & 12)

## Part A — IEEE Publication Readiness Checklist
- [x] **No-Modification Guarantee:** `datasets/`, `src/`, `backend/`, `frontend/`, trained `.pt` checkpoints, and frozen CSV/parquet artifacts remain 100% unmodified during Phase 11.
- [x] **Zero Fabrication & Statistical Candor:** All metrics originate verbatim from `outputs/final_experiments/`; non-significant DeLong tests (`p = 0.0958` vs Concat, `p = 0.5476` vs LateFusion), zero paired `k = 5..7` patients, CPU-only GPU `N/A`, and higher unimodal EHR (`0.7331`) AUC are reported candidly.
- [x] **Track Separation:** Paired TCGA-BRCA (`n = 122`, T1 vs T2+) and Unimodal Track B benchmarks (`k = 1`) are separated consistently across every table, figure, and prose section.
- [x] **Visual Asset Completeness (`13` Vector `.svg` + `13` 300-DPI `.png`):** System Architecture (`fig01`), Fusion Architecture (`fig02`), Clinical & Research Workflow (`fig03`), Dataset Pipeline (`fig04`), Prediction Pipeline (`fig05`), ROC & PR Curves (`fig06`), Confusion Matrices (`fig07`), Calibration & Triage (`fig08`), Performance & RNA PCA-16 Ablation (`fig09`), Missing Modality & BUSI Noise (`fig10`), Detached Efficiency Profiling (`fig11`), XAI Attention / Faithfulness / SHAP (`fig12`), and Grad-CAM Spatial Composite (`fig13`).
- [x] **Publication Tables (`Table I` – `Table XII`):** Exported in both Markdown (`docs/research/tables/PUBLICATION_TABLES.md`) and LaTeX (`docs/research/tables/publication_tables.tex`).
- [x] **Sequential Citation Audit:** `[1]` through `[19]` verified programmatically in strictly ascending first-appearance order with zero orphan references or missing links.

## Part B — Reviewer Response Verification Checklist
- [x] **Where is patient leakage prevented?** `outputs/final_experiments/phase1_audit_report.json` confirms `train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`, and namespace separation of ID `8913`.
- [x] **Do absent modalities receive zero attention?** `outputs/final_experiments/evaluation/xai/modality_attention_weights.csv` asserts `max_weight_when_absent == 0.0` across `75` missing EHR and `7` missing histopathology slots.
- [x] **Is gating causally faithful?** `faithfulness_ablation.csv` records `0.3049` mean `|ΔP|` (`36.07%` flips) when masking `w_max` versus `0.0115` (`0.82%` flips) when masking `w_min`.
- [x] **Are parameters detached from `54K` genomic bloat?** `phase2_encoder_audit.csv` and `final_proposed_config.json` verify `gse45827_instantiated_in_tcga_mode: false` and `85,638` total parameters (`0.327 MB`).
- [x] **Do regression and live CDSS checks pass?** Verified by running `python -m unittest discover -s d:\BreastCancer-Multimodal-AI\tests -p "test_*.py" -v` (`81` tests) cleanly after all documentation updates.
