# Experimental Validation Report (Module 2)

**Source of Truth:** Frozen experiment artifacts in `outputs/final_experiments/` and configuration specifications in `configs/*.yaml`.  
**Protocol Separation:** Track A evaluates missing-modality multimodal fusion strictly on the paired TCGA-BRCA cohort (`n = 122`, pathologic T-stage `T1` vs `T2+`, `72` positive / `50` negative) using 5-fold patient-disjoint cross-validation (`26, 25, 24, 24, 23` patients per fold). Track B evaluates standalone unimodal encoders on held-out patient-disjoint test splits (`70/15/15`) or within-TCGA 5-fold CV without cross-dataset synthesis.

---

## 1. Track B — Unimodal Clinical & Imaging Benchmarks (Part A)

| Model ID | Cohort & Task | Eval Protocol (`n_eval`) | Acc | Bal. Acc | Prec | Recall | Spec | F1 | ROC-AUC | PR-AUC | Brier | ECE | Params | Weight (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `clinical_wbcd` | WBCD Clinical (Benign vs Malig) | Held-Out Test (`85`) | `0.9412` | `0.9466` | `0.8857` | `0.9688` | `0.9245` | `0.9254` | `0.9882` | `0.9872` | `0.0410` | `0.0647` | `43,490` | `0.166` |
| `genomic_gse45827` | GSE45827 Microarray (Cancer vs Ctrl) | Held-Out Test (`22`) | `0.8636` | `0.9286` | `1.0000` | `0.8571` | `1.0000` | `0.9231` | `1.0000` | `1.0000` | `0.1481` | `0.3562` | `14,114,568` | `53.843` |
| `histopathology_idc` | IDC Patch Histopathology | Held-Out Test (`544`) | `0.8070` | `0.8070` | `0.7993` | `0.8199` | `0.7941` | `0.8094` | `0.8838` | `0.8799` | `0.1400` | `0.0474` | `153,650` | `0.586` |
| `ultrasound` | BUSI Ultrasound | Held-Out Test (`116`) | `0.7845` | `0.6787` | `0.6364` | `0.4516` | `0.9059` | `0.5283` | `0.7689` | `0.5093` | `0.1745` | `0.1233` | `153,362` | `0.585` |
| `ehr_brca` | BRCA EHR (Alive vs Dead) | Held-Out Test (`48`) | `0.7500` | `0.7179` | `0.4000` | `0.6667` | `0.7692` | `0.5000` | `0.6125` | `0.2950` | `0.2134` | `0.2555` | `63,618` | `0.243` |
| `mammography` | CBIS-DDSM Mammography | Held-Out Test (`135`) | `0.5852` | `0.5330` | `0.6364` | `0.1186` | `0.9474` | `0.2000` | `0.5700` | `0.5491` | `0.2792` | `0.2262` | `153,362` | `0.585` |
| `mri` | TCGA MRI Slices | Held-Out Test (`288`) | `0.5556` | `0.4896` | `0.6600` | `0.6875` | `0.2917` | `0.6735` | `0.4808` | `0.6436` | `0.3054` | `0.2480` | `153,362` | `0.585` |
| `tcga_ehr_33` | TCGA EHR-33 (T-Stage) | 5-Fold OOF (`47`) | `0.7021` | `0.6992` | `0.7692` | `0.7143` | `0.6842` | `0.7407` | `0.7331` | `0.7516` | `0.2131` | `0.1374` | `23,170` | `0.088` |
| `tcga_mri` | TCGA MRI Patient (T-Stage) | 5-Fold OOF (`122`) | `0.6557` | `0.6503` | `0.7206` | `0.6806` | `0.6200` | `0.7000` | `0.6522` | `0.7347` | `0.2419` | `0.1124` | `8,514` | `0.032` |
| `tcga_rna_cnv_331` | TCGA RNA_CNV-331 (T-Stage) | 5-Fold OOF (`122`) | `0.5574` | `0.5517` | `0.6364` | `0.5833` | `0.5200` | `0.6087` | `0.4825` | `0.5590` | `0.3591` | `0.3014` | `68,034` | `0.260` |
| `tcga_svs` | TCGA Histopath SVS (T-Stage) | 5-Fold OOF (`115`) | `0.5304` | `0.5175` | `0.6061` | `0.5882` | `0.4468` | `0.5970` | `0.4790` | `0.5909` | `0.2590` | `0.0866` | `8,514` | `0.032` |

---

## 2. Track A — Dual-Modal Transformer Cross-Attention Baselines (Part B)

Evaluated strictly on overlapping pairwise subsets of the TCGA-BRCA cohort via 5-fold patient-disjoint CV:

| Pair ID | Modality Pair | `n_eval` | Acc | Bal. Acc | Prec | Recall | Spec | F1 | OOF ROC-AUC | PR-AUC | CV Mean ± SD (AUC) | Brier | ECE | Params |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `mri_histopathology` | MRI + SVS | `115` | `0.6000` | `0.5895` | `0.6667` | `0.6471` | `0.5319` | `0.6567` | `0.6270` | `0.6949` | `0.6432 ± 0.0807` | `0.2553` | `0.1792` | `325,003` |
| `histopathology_ehr` | SVS + EHR-33 | `41` | `0.5854` | `0.5925` | `0.7000` | `0.5600` | `0.6250` | `0.6222` | `0.6250` | `0.7594` | `0.6017 ± 0.2651` | `0.2715` | `0.2599` | `339,659` |
| `mri_ehr` | MRI + EHR-33 | `47` | `0.6596` | `0.6297` | `0.6875` | `0.7857` | `0.4737` | `0.7333` | `0.6165` | `0.6226` | `0.5917 ± 0.2092` | `0.2798` | `0.2722` | `339,659` |
| `rna_cnv_ehr` | RNA_CNV-331 + EHR-33 | `47` | `0.6383` | `0.6118` | `0.6774` | `0.7500` | `0.4737` | `0.7119` | `0.6147` | `0.6376` | `0.6556 ± 0.1091` | `0.3269` | `0.3382` | `399,179` |
| `histopathology_rna_cnv` | SVS + RNA_CNV-331 | `115` | `0.4870` | `0.4479` | `0.5556` | `0.6618` | `0.2340` | `0.6040` | `0.4703` | `0.6433` | `0.4451 ± 0.1533` | `0.4507` | `0.4625` | `384,523` |
| `mri_rna_cnv` | MRI + RNA_CNV-331 | `122` | `0.4508` | `0.4186` | `0.5309` | `0.5972` | `0.2400` | `0.5621` | `0.4600` | `0.5995` | `0.4531 ± 0.0782` | `0.4692` | `0.4736` | `384,523` |

---

## 3. Track A — Unified 7-Modality Multimodal Models & RNA PCA-16 Ablation (Part C)

All unified 7-modality models handle real missingness (`k = 2..4` across `n = 122` TCGA patients):

| Architecture | RNA Repr. | CV ROC-AUC (Mean ± SD) | CV F1 (Mean ± SD) | OOF ROC-AUC (95% CI) | OOF PR-AUC | OOF Acc | OOF F1 | ECE Raw -> Cal | Brier Raw -> Cal | Params | Size (MB) |
|---|---|---:|---:|---|---:|---:|---:|---|---|---:|---:|
| `ConcatFusionNet` | `raw_331` | `0.5014 ± 0.1387` | `0.5493 ± 0.1223` | `0.5192 [0.4151, 0.6218]` | `0.6132` | `0.5164` | `0.5564` | `0.4596 -> 0.1154` | `0.4637 -> 0.2621` | `197,762` | `0.754` |
| `LateFusionEnsemble` | `raw_331` | `0.6012 ± 0.0923` | `0.5696 ± 0.0657` | `0.5306 [0.4242, 0.6374]` | `0.6302` | `0.5246` | `0.5672` | `0.2819 -> 0.0815` | `0.3165 -> 0.2488` | `133,774` | `0.510` |
| `Proposed 7-Mod` | `raw_331` | `0.4962 ± 0.0629` | `0.6132 ± 0.0489` | `0.4906 [0.3747, 0.5954]` | `0.5645` | `0.5246` | `0.6133` | `0.4033 -> 0.0881` | `0.4167 -> 0.2567` | `125,958` | `0.480` |
| `ConcatFusionNet` | `pca_16` | `0.5007 ± 0.1731` | `0.5803 ± 0.1607` | `0.4461 [0.3387, 0.5492]` | `0.5619` | `0.5082` | `0.5833` | `0.4853 -> 0.1734` | `0.4783 -> 0.2723` | `157,442` | `0.601` |
| `LateFusionEnsemble` | `pca_16` | `0.5235 ± 0.1091` | `0.5608 ± 0.1190` | `0.5031 [0.3941, 0.6065]` | `0.5872` | `0.4836` | `0.5655` | `0.2666 -> 0.1209` | `0.3220 -> 0.2551` | `93,454` | `0.356` |
| **`Proposed 7-Mod (Active)`** | **`pca_16`** | **`0.5701 ± 0.1027`** | **`0.6454 ± 0.0863`** | **`0.5286 [0.4204, 0.6329]`** | **`0.6426`** | **`0.5656`** | **`0.6443`** | **`0.3408 -> 0.1250`** | **`0.3723 -> 0.2615`** | **`85,638`** | **`0.327`** |

Note on Multi-Task Auxiliary Heads stored in `final_proposed_config.json`:
- **Head A (Diagnosis benchmark, `n_train=1,593`, `n_val=341`, `n_test=342`):** `Val AUC = 0.8855`, `Test AUC = 0.8822`, `PR-AUC = 0.8873`, `Accuracy = 0.7865`, `F1 = 0.7559`.
- **Head C (Survival benchmark, `n_train=225`, `n_val=48`, `n_test=48`):** `Val AUC = 0.5394`, `Test AUC = 0.5798`, `PR-AUC = 0.4109`, `Accuracy = 0.3750`, `F1 = 0.4643`.

---

## 4. Stress-Test & Robustness Validation (Exp 5, Exp 6, Exp 7)

### Exp 5 & 6: Missing-Modality Resilience (`Proposed 7-Mod` vs Baselines, `n=122` / `n=115`)
- **Single-Drop (Exp 5):** Under `drop_histopathology`, Proposed maintains `0.5269` (`99.68%` retention); under `drop_ehr`, `0.5192` (`98.21%`); under `drop_mri`, `0.4908` (`92.85%`); under `drop_rna_cnv`, `0.6197` (`117.24%` retention, confirming that removing noisy high-dimensional copy-number embeddings improves MRI+SVS+EHR signal clarity across all three fusion models).
- **Fallback Sweeps (Exp 6):** Proposed achieves `0.5947` (`mri_only`), `0.5978` (`svs_plus_mri`), `0.5382` (`svs_only`, `n=115` vs `0.4143` Concat / `0.4180` LateFusion), and `0.4653` (`rna_only` vs `0.3747` / `0.4078`), showing consistently stronger single-modality fallback retention.

### Exp 7: BUSI Ultrasound Synthetic Noise Degradation (`n=116`)
- Clean baseline: `ROC-AUC = 0.7689`, `PR-AUC = 0.5093`, `Acc = 0.7845`, `F1 = 0.5283`, `ECE = 0.1233`.
- **Gaussian:** drops to `0.6046` (`σ=0.05`), `0.5112` (`σ=0.10`), `0.5526` (`σ=0.20`), `0.5833` (`σ=0.30`).
- **Salt & Pepper:** drops sharply to `0.5935` (`p=0.02`), `0.4349` (`p=0.05`), `0.4501` (`p=0.10`).
- **Speckle:** degrades progressively to `0.6304` (`σ=0.10`), `0.6034` (`σ=0.20`), `0.5404` (`σ=0.35`).
