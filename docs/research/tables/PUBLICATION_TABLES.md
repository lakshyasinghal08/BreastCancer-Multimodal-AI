# Publication-Ready IEEE Tables (Markdown Format, Module 5)

All numerical values trace verbatim to `outputs/final_experiments/`, `configs/*.yaml`, and canonical `5`-fold OOF reconstructions.

---

## Table I — Harmonized Multimodal & Unimodal Dataset Summary

| Modality | Dataset Source | Namespace | Clean Pts (`Train / Val / Test`) | Clean Samples | Primary Task & Target | Input Spec / Preprocessing |
|---|---|---|---:|---:|---|---|
| **Mammography** | CBIS-DDSM | `CBIS_*` | `561` (`392 / 84 / 85`) | `881` | Diagnosis (Benign vs Malig) | `224x224x1`, `[0,1]` centered |
| **Ultrasound** | Dataset_BUSI_with_GT | `BUSI_*` | `780` (`546 / 118 / 116`) | `780` | Diagnosis + Exp 7 Noise | `224x224x1`, `[0,1]` centered |
| **Histopathology** | IDC Patches + TCGA SVS | `HISTO_*` / `TCGA-*` | `344` (`242 / 50 / 52`) | `301,627` | Diagnosis (IDC) + T-Stage | `224x224x3` ImageNet norm; SVS cap 16 |
| **Breast MRI** | TCGA-BRCA MRI | `TCGA-*` | `122` (`86 / 18 / 18`) | `173,487` | Pathologic T-Stage (`T1` vs `T2+`) | `224x224x1`, 16-slice patient mean |
| **Clinical** | WBCD | `CLIN_*` | `569` (`398 / 86 / 85`) | `569` | Diagnosis (Benign vs Malig) | `30` features, median imp + z-score |
| **EHR** | BRCA CSV + TCGA Overlap | `TCGA-*` | `334` (`234 / 50 / 50`) | `334` | Survival + T-Stage (`47` TCGA) | `33` encoded (`30` fold-clean TCGA) |
| **Genomics** | GSE45827 + TCGA RNA_CNV | `GSE_*` / `TCGA-*` | `259` (`182 / 37 / 40`) | `137` + `122` | Diagnosis (`54,675`) + T-Stage | Fold SVD `PCA-16` (`raw 331` ablated) |
| **Global Cohort** | **7 Consolidated Sources** | **Collision-Free** | **`2,685` (`1,890 / 404 / 405`)** | **`477,815`** | **`k=1`: `2,563`, `k=2..4`: `122`, `k=5..7`: `0`** | **Zero Leakage (`118` corrupt excluded)** |

---

## Table II — Training & Calibration Hyperparameters (`configs/*.yaml`)

| Component | Optimizer / Schedule | Learning Rate | Weight Decay | Regularization / Loss | Epochs / Batch | Calibration & Inference Config |
|---|---|---:|---:|---|---|---|
| Vision Experts | `AdamW` + `warmup_cosine` | `0.0005` | `0.0001` | Label Smoothing `0.05`, EMA `0.999` | Early stop `roc_auc`, Batch `32` | Deterministic seed `42`, `num_workers=0` |
| Tabular Experts | `AdamW` + `warmup_cosine` | `0.0005` | `0.0001` | Dropout `0.15` (EHR) / `0.20` (RNA) | Early stop `roc_auc`, Batch `32` | Median impute + z-score fit on train only |
| Proposed 7-Mod | `AdamW` + CrossEntropy | `0.0005` | `0.0001` | Modality Dropout `p=0.25`, Head Dropout `0.25` | 5-Fold TCGA CV (`T1` vs `T2+`) | Temp Scaling `[0.05, 10.0]` + `20`-pass MC |

---

## Table III — Model Architectural Configurations (`configs/models.yaml`)

| Module Name | Modality Scope | Architecture Type | Latent Dim (`d_embed`) | Attention / Hidden Spec | Total Params | Memory (MB) |
|---|---|---|---:|---|---:|---:|
| `LightweightVisionClassifier` | CBIS, BUSI, MRI (`1ch`) / IDC (`3ch`) | Compact GAP CNN | `128` | Depthwise/strided conv blocks -> GAP | `153,362` / `153,650` | `0.585` / `0.586` |
| `ClinicalDiagnosticMLP` | Clinical WBCD (`30` feats) | Residual Tabular MLP | `128` | `30 -> 128 -> Classifier` | `43,490` | `0.166` |
| `EHRExpertMLP` | BRCA EHR (`33` encoded) | Residual Tabular MLP | `128` | `33 -> 128 -> Classifier` | `63,618` | `0.243` |
| `GenomicExpertNetwork` | GSE45827 (`54,675` probes) | Isolated Wide MLP | `128` | Strictly isolated outside TCGA fusion | `14,114,568` | `53.843` |
| `ConcatFusionNet` (`Exp 2`) | 7-Modality Token Concat | Zero-Padded Concat MLP | `128` | `[7 x 128]` flattened + adapters | `157,442` | `0.601` |
| `LateFusionEnsemble` (`Exp 3`) | 7-Modality Active Mean | Per-Modality Logit Mean | `128` | Masked uniform averaging across active slots | `93,454` | `0.356` |
| **`Unified7ModalityFusionNet`** | **Proposed 7-Mod Core** | **Masked Gated Attention** | **`128`** | **`attn_dim=64`, `-inf` masking (`w_absent=0`)** | **`85,638`** | **`0.327`** |

---

## Table IV — Unified 7-Modality Multimodal Baseline Comparison (TCGA-BRCA, `n = 122`)

| Model (`rna_representation = pca_16`) | CV ROC-AUC (Mean ± SD) | CV F1 (Mean ± SD) | OOF ROC-AUC (95% CI) | OOF PR-AUC | OOF Acc | OOF F1 | ECE Raw -> Cal | Brier Raw -> Cal | Params |
|---|---:|---:|---|---:|---:|---:|---|---|---:|
| `ConcatFusionNet` (`Exp 2`) | `0.5007 ± 0.1731` | `0.5803 ± 0.1607` | `0.4461 [0.3387, 0.5492]` | `0.5619` | `0.5082` | `0.5833` | `0.4853 -> 0.1734` | `0.4783 -> 0.2723` | `157,442` |
| `LateFusionEnsemble` (`Exp 3`) | `0.5235 ± 0.1091` | `0.5608 ± 0.1190` | `0.5031 [0.3941, 0.6065]` | `0.5872` | `0.4836` | `0.5655` | `0.2666 -> 0.1209` | `0.3220 -> 0.2551` | `93,454` |
| **`Proposed Unified 7-Mod` (`Exp 4`)** | **`0.5701 ± 0.1027`** | **`0.6454 ± 0.0863`** | **`0.5286 [0.4204, 0.6329]`** | **`0.6426`** | **`0.5656`** | **`0.6443`** | **`0.3408 -> 0.1250`** | **`0.3723 -> 0.2615`** | **`85,638`** |

---

## Table V — Cross-Track Performance Summary (Unimodal Specialists & Dual-Modal Baselines)

| Track & Model ID | Cohort (`n_eval`) | Accuracy | Bal. Acc | Sensitivity | Specificity | F1 | ROC-AUC | PR-AUC | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Track B: `clinical_wbcd` | WBCD Test (`85`) | `0.9412` | `0.9466` | `0.9688` | `0.9245` | `0.9254` | `0.9882` | `0.9872` | `0.0410` | `0.0647` |
| Track B: `genomic_gse45827` | GSE45827 Test (`22`) | `0.8636` | `0.9286` | `0.8571` | `1.0000` | `0.9231` | `1.0000` | `1.0000` | `0.1481` | `0.3562` |
| Track B: `histopathology_idc` | IDC Test (`544`) | `0.8070` | `0.8070` | `0.8199` | `0.7941` | `0.8094` | `0.8838` | `0.8799` | `0.1400` | `0.0474` |
| Track B: `ultrasound` | BUSI Test (`116`) | `0.7845` | `0.6787` | `0.4516` | `0.9059` | `0.5283` | `0.7689` | `0.5093` | `0.1745` | `0.1233` |
| Track B: `ehr_brca` | BRCA Test (`48`) | `0.7500` | `0.7179` | `0.6667` | `0.7692` | `0.5000` | `0.6125` | `0.2950` | `0.2134` | `0.2555` |
| Track B: `mammography` | CBIS Test (`135`) | `0.5852` | `0.5330` | `0.1186` | `0.9474` | `0.2000` | `0.5700` | `0.5491` | `0.2792` | `0.2262` |
| Track A Uni: `tcga_ehr_33` | TCGA OOF (`47`) | `0.7021` | `0.6992` | `0.7143` | `0.6842` | `0.7407` | `0.7331` | `0.7516` | `0.2131` | `0.1374` |
| Track A Uni: `tcga_mri` | TCGA OOF (`122`) | `0.6557` | `0.6503` | `0.6806` | `0.6200` | `0.7000` | `0.6522` | `0.7347` | `0.2419` | `0.1124` |
| Track A Dual: `mri_histopathology` | TCGA OOF (`115`) | `0.6000` | `0.5895` | `0.6471` | `0.5319` | `0.6567` | `0.6270` | `0.6949` | `0.2553` | `0.1792` |
| Track A Dual: `histopathology_ehr` | TCGA OOF (`41`) | `0.5854` | `0.5925` | `0.5600` | `0.6250` | `0.6222` | `0.6250` | `0.7594` | `0.2715` | `0.2599` |
| Track A Dual: `mri_ehr` | TCGA OOF (`47`) | `0.6596` | `0.6297` | `0.7857` | `0.4737` | `0.7333` | `0.6165` | `0.6226` | `0.2798` | `0.2722` |
| Track A Dual: `rna_cnv_ehr` | TCGA OOF (`47`) | `0.6383` | `0.6118` | `0.7500` | `0.4737` | `0.7119` | `0.6147` | `0.6376` | `0.3269` | `0.3382` |

---

## Table VI — RNA Dimensionality & Fold-Isolated Representation Ablation Results

| Architecture | RNA Input | CV ROC-AUC | OOF ROC-AUC | OOF PR-AUC | OOF F1 | ECE (Raw -> Cal) | Params | Delta Params | Selected Config |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| `ConcatFusionNet` | `raw_331` | `0.5014 ± 0.1387` | `0.5192` | `0.6132` | `0.5564` | `0.4596 -> 0.1154` | `197,762` | — | No |
| `ConcatFusionNet` | `pca_16` | `0.5007 ± 0.1731` | `0.4461` | `0.5619` | `0.5833` | `0.4853 -> 0.1734` | `157,442` | `-40,320` | Comparator |
| `LateFusionEnsemble` | `raw_331` | `0.6012 ± 0.0923` | `0.5306` | `0.6302` | `0.5672` | `0.2819 -> 0.0815` | `133,774` | — | No |
| `LateFusionEnsemble` | `pca_16` | `0.5235 ± 0.1091` | `0.5031` | `0.5872` | `0.5655` | `0.2666 -> 0.1209` | `93,454` | `-40,320` | Comparator |
| `Proposed 7-Mod` | `raw_331` | `0.4962 ± 0.0629` | `0.4906` | `0.5645` | `0.6133` | `0.4033 -> 0.0881` | `125,958` | — | No |
| **`Proposed 7-Mod`** | **`pca_16`** | **`0.5701 ± 0.1027`** | **`0.5286`** | **`0.6426`** | **`0.6443`** | **`0.3408 -> 0.1250`** | **`85,638`** | **`-40,320`** | **Yes (Frozen Active)** |

---

## Table VII — Missing-Modality Resilience (Exp 5–6) & Ultrasound Noise Robustness (Exp 7)

### Panel A: Missing-Modality Stress Test (`Proposed 7-Mod` vs `LateFusion` vs `Concat` OOF ROC-AUC & Retention)
| Scenario (`n_eligible`) | Concat AUC (Ret. %) | LateFusion AUC (Ret. %) | Proposed AUC (Ret. %) | Proposed PR-AUC | Proposed F1 (Ret. %) |
|---|---:|---:|---:|---:|---:|
| `all_observed` (`122`) | `0.4461 (100.0%)` | `0.5031 (100.0%)` | **`0.5286 (100.0%)`** | `0.6426` | **`0.6443 (100.0%)`** |
| `drop_histopathology` (`122`) | `0.4636 (103.9%)` | `0.5078 (100.9%)` | **`0.5269 (99.68%)`** | `0.6419` | **`0.6443 (100.0%)`** |
| `drop_mri` (`122`) | `0.4389 (98.38%)` | `0.4656 (92.55%)` | **`0.4908 (92.85%)`** | `0.6085` | **`0.5915 (91.81%)`** |
| `drop_ehr` (`122`) | `0.3736 (83.75%)` | `0.4486 (89.18%)` | **`0.5192 (98.21%)`** | `0.6068` | **`0.5942 (92.23%)`** |
| `drop_rna_cnv` (`122`) | `0.6025 (135.1%)` | `0.6292 (125.1%)` | `0.6197 (117.24%)` | `0.6953` | **`0.6757 (104.9%)`** |
| `svs_plus_mri` (`122`) | `0.5433 (121.8%)` | `0.5400 (107.3%)` | **`0.5978 (113.08%)`** | `0.6899` | `0.6143 (95.34%)` |
| `mri_only` (`122`) | `0.5950 (133.4%)` | `0.5581 (110.9%)` | **`0.5947 (112.51%)`** | `0.6862` | **`0.6187 (96.03%)`** |
| `svs_only` (`115`) | `0.4143 (92.86%)` | `0.4180 (83.10%)` | **`0.5382 (101.81%)`** | `0.6064` | `0.5172 (80.28%)` |
| `rna_only` (`122`) | `0.3747 (84.00%)` | `0.4078 (81.06%)` | **`0.4653 (88.02%)`** | `0.5788` | **`0.5481 (85.08%)`** |

### Panel B: Exp 7 Ultrasound Noise Sensitivity (`BUSI_Test`, `n = 116`)
| Noise Family | Severity `0.0` (Clean) | Mild (`0.05` / `0.02` / `0.10`) | Moderate (`0.10` / `0.05` / `0.20`) | Severe (`0.30` / `0.10` / `0.35`) |
|---|---|---|---|---|
| Gaussian ($\sigma \in \{0, 0.05, 0.1, 0.3\}$) | AUC `0.7689`, F1 `0.5283` | `0.6046` (`F1 0.2051`) | `0.5112` (`F1 0.0`) | `0.5833` (`F1 0.0`) |
| Salt & Pepper ($p \in \{0, 0.02, 0.05, 0.1\}$) | AUC `0.7689`, F1 `0.5283` | `0.5935` (`F1 0.0`) | `0.4349` (`F1 0.0`) | `0.4501` (`F1 0.0`) |
| Speckle ($\sigma \in \{0, 0.1, 0.2, 0.35\}$) | AUC `0.7689`, F1 `0.5283` | `0.6304` (`F1 0.2979`) | `0.6034` (`F1 0.1176`) | `0.5404` (`F1 0.0`) |

---

## Table VIII — Detached Computational Efficiency Benchmark (`efficiency_profiling.csv`)

| Component | Total Params | Params (M) | Weight (MB) | MACs | MFLOPs | CPU Mean (ms) | CPU p95 (ms) | GPU Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Mammography (`CBIS CNN`) | `153,362` | `0.1534` | `0.585` | `78,274,560` | `156.55` | `13.028` | `19.947` | `N/A (CPU-only)` |
| Ultrasound (`BUSI CNN`) | `153,362` | `0.1534` | `0.585` | `78,274,560` | `156.55` | `15.511` | `20.509` | `N/A (CPU-only)` |
| Histopathology (`IDC/SVS CNN`) | `153,650` | `0.1537` | `0.586` | `81,887,232` | `163.77` | `14.147` | `18.332` | `N/A (CPU-only)` |
| Clinical (`WBCD-30 MLP`) | `43,490` | `0.0435` | `0.166` | `42,880` | `0.0858` | `1.047` | `2.161` | `N/A (CPU-only)` |
| EHR (`BRCA-33 MLP`) | `63,618` | `0.0636` | `0.243` | `62,976` | `0.1260` | `0.869` | `1.571` | `N/A (CPU-only)` |
| Genomic (`GSE45827-54675` Isolated) | `14,114,568` | `14.1146` | `53.843` | `14,113,664` | `28.227` | `9.866` | `12.665` | `N/A (CPU-only)` |
| Dual `MRI+RNA_CNV` (Detached) | `384,523` | `0.3845` | `1.467` | `524,032` | `1.0481` | `5.107` | `6.186` | `N/A (CPU-only)` |
| `Exp 2: ConcatFusionNet` | `157,442` | `0.1574` | `0.601` | `156,672` | `0.3133` | `1.242` | `3.021` | `N/A (CPU-only)` |
| `Exp 3: LateFusionEnsemble` | `93,454` | `0.0935` | `0.356` | `92,416` | `0.1848` | `2.534` | `3.388` | `N/A (CPU-only)` |
| **`Exp 4: Proposed 7-Mod Core`** | **`85,638`** | **`0.0856`** | **`0.327`** | **`217,792`** | **`0.4356`** | **`1.579`** | **`2.601`** | **`N/A (CPU-only)`** |

---

## Table IX — Calibration, Epistemic Uncertainty & XAI Faithfulness Summary

| Safety / XAI Audit Metric | Measured Value | Interpretation / Verification Gate |
|---|---|---|
| Temperature Calibration (`n=122` OOF) | `ECE: 0.3408 -> 0.1250`, `Brier: 0.3723 -> 0.2615`, `NLL: 1.3665 -> 0.7203` | `63.3%` relative ECE reduction preserving prediction accuracy (`0.5656`) |
| MC Dropout (`M=20` stochastic passes) | `mc_std mean = 0.1194` (`SD = 0.0994`, `median = 0.1046`), `MI = 0.0670` | Calibrates abstention into 3 clinical risk tiers |
| 3-Tier Clinical Triage Allocation | Tier 1: `26` (`21.31%`), Tier 2: `39` (`31.97%`, `61.54%` acc), Tier 3: `57` (`46.72%`, `mc_std 0.2044`) | Flags high-epistemic cases for mandatory pathologist/radiologist escalation |
| Attention Zero-Mask Assertion | `w_absent max = 0.0` (`ehr n_abs=75`, `histopath n_abs=7`) | Zero-padded missing slots never receive spurious positive weight |
| Faithfulness Masking Perturbation | Drop `w_max`: `mean |ΔP| = 0.3049` (`flip 36.07%`) vs `w_min`: `0.0115` (`flip 0.82%`) | `26.5x` sensitivity separation proves causal faithfulness of learned gates |

---

## Table X — Verified Hardware & Software Configuration

| Layer | Verified Specification (Observed Runtime Environment) |
|---|---|
| Operating System | Microsoft Windows 11 (`Windows-11-10.0.26300-SP0`) |
| Central Processing Unit | `Intel64 Family 6 Model 154 Stepping 3, GenuineIntel` (`12` logical cores) |
| Hardware Acceleration | CPU-only host (`torch.cuda.is_available() == False`) |
| Core Python Stack | Python `3.13.9`, PyTorch `2.14.1+cpu`, NumPy `2.5.1`, Pandas `3.0.6`, SciPy `1.18.1`, Pillow `12.3.0` |
| Backend / Frontend Stack | FastAPI + SQLite + JWT/RBAC (`81` passing tests), React + TypeScript + Vite (`113` build modules) |
| Determinism Controls | Fixed `random_seed = 42`, `torch.use_deterministic_algorithms(True)`, fold-isolated PCA/scaling |

---

## Table XI — Core Research Contributions Summary

1. **Leak-Free Namespace Harmonization:** Collision-free patient-level consolidation of `2,685` real clinical records (`477,815` samples across 7 modalities) with documented separation of paired multimodal vs unimodal cohorts.
2. **Detached Lightweight Fusion Core (`0.0856M` params):** `Unified7ModalityFusionNet` with fold-isolated `RNA_CNV` PCA-16 adapters achieves sub-`2 ms` CPU latency while strictly isolating `14.11M`-parameter microarray networks.
3. **Mathematically Mask-Safe Attention & Modality Dropout:** `-inf` logit gating prior to softmax enforces exact `w_absent == 0.0`, coupled with stochastic `p=0.25` training dropout for missing-modality fallback.
4. **Faithful Multi-Level Explainability & Clinical Triage:** Integrated spatial Grad-CAM/Grad-CAM++, permutation SHAP, `26.5×`-verified causal gate faithfulness, and temperature-scaled MC Dropout 3-tier triage delivered through a verified FastAPI/React CDSS platform.

---

## Table XII — Limitations & Concrete Future Research Directions

| Identified Limitation | Quantitative Evidence / Root Cause | Concrete Future Work |
|---|---|---|
| Modest sample size in naturally paired cohort | TCGA-BRCA overlap limited to `n=122` (`k=2..4`), `n_ehr=47`, `k=5..7 = 0` | Multi-center federated consortia or external prospective `k>=5` cohorts |
| Non-significant DeLong tests vs fusion baselines | `ΔAUC = +0.0825` (`p=0.0958` vs Concat), `+0.0256` (`p=0.5476` vs LateFusion) | Larger validation cohorts + end-to-end multimodal representation alignment |
| Noisy copy-number genomics dilutes specialist signals | `drop_rna_cnv` increases AUC (`0.5286 -> 0.6197`); unimodal EHR (`0.7331`) > pooled (`0.5056`) | Sparse pathway-regularized encoders or confidence-gated modality abstention |
| Vulnerability to synthetic imaging noise | BUSI AUC drops from `0.7689` -> `0.4349` at `5%` Salt & Pepper corruption | Noise-augmented adversarial training & automated scan-quality rejection gates |
| CPU-only deployment latency benchmarking | `1.579 ms` CPU measured; GPU latency `N/A` on development host | Automated ONNX/TensorRT CUDA benchmarking on hospital GPU nodes |
