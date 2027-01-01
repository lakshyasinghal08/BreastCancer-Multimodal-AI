# Statistical Validation Report (Module 3)

**Verification Source:** Reconstructed directly from frozen 5-fold PCA-16 checkpoints (`outputs/final_experiments/multimodal/{proposed_folds,concat_baseline,late_fusion}/fold_{0..4}_model.pt`), `outputs/final_experiments/evaluation/statistical_validation.csv`, and held-out prediction parquets under `outputs/final_experiments/`. Random seed fixed at `42`, bootstrap resamples `B = 1,000`.

---

## 1. 5-Fold Cross-Validation Distribution Statistics (TCGA-BRCA, `n = 122`)

Sample standard deviation ($s$, `ddof=1`), sample variance ($s^2$), median, and interquartile range ($\text{IQR} = Q_3 - Q_1$) across the 5 patient-disjoint folds (`n_test = [26, 25, 24, 24, 23]`):

| Model & Metric | Mean | Median | Sample SD ($s$) | Sample Variance ($s^2$) | IQR | Min – Max |
|---|---:|---:|---:|---:|---:|---|
| **Proposed 7-Mod** — `ROC-AUC` | `0.5701` | `0.5865` | `0.1027` | `0.0106` | `0.0272` | `0.4126 – 0.6993` |
| **Proposed 7-Mod** — `PR-AUC` | `0.6792` | `0.6839` | `0.1388` | `0.0193` | `0.2504` | `0.5373 – 0.8384` |
| **Proposed 7-Mod** — `Accuracy` | `0.5648` | `0.5217` | `0.1252` | `0.0157` | `0.0954` | `0.4167 – 0.7500` |
| **Proposed 7-Mod** — `F1-Score` | `0.6454` | `0.6207` | `0.0863` | `0.0074` | `0.1508` | `0.5625 – 0.7500` |
| **Proposed 7-Mod** — `ECE (Raw)` | `0.3989` | `0.4420` | `0.0955` | `0.0091` | `0.1235` | `0.2814 – 0.5108` |
| **Proposed 7-Mod** — `ECE (Calibrated)` | `0.2084` | `0.2377` | `0.0750` | `0.0056` | `0.0430` | `0.0785 – 0.2594` |
| **Proposed 7-Mod** — `Brier (Calibrated)` | `0.2621` | `0.2513` | `0.0303` | `0.0009` | `0.0466` | `0.2303 – 0.3001` |
| **Proposed 7-Mod** — `Temperature T` | `6.6074` | `5.2906` | `3.1543` | `9.9494` | `5.9128` | `3.6591 – 10.0000` |
| **ConcatFusionNet** — `ROC-AUC` | `0.5007` | `0.4812` | `0.1731` | `0.0300` | `0.1282` | `0.3205 – 0.7762` |
| **ConcatFusionNet** — `F1-Score` | `0.5803` | `0.6429` | `0.1607` | `0.0258` | `0.0202` | `0.2963 – 0.6923` |
| **LateFusionEnsemble** — `ROC-AUC` | `0.5235` | `0.5245` | `0.1091` | `0.0119` | `0.0526` | `0.3526 – 0.6503` |
| **LateFusionEnsemble** — `F1-Score` | `0.5608` | `0.5833` | `0.1190` | `0.0142` | `0.0737` | `0.3571 – 0.6471` |

**Interpretation:** Proposed 7-Mod exhibits the lowest cross-fold variance in F1 (`0.0074`, SD `0.0863`) and ROC-AUC (`0.0106`, SD `0.1027`) among all unified 7-modality models, compared against ConcatFusionNet (`AUC var = 0.0300`, SD `0.1731`).

---

## 2. Out-of-Fold Confusion Matrices, Distribution Moments & 95% Bootstrap CIs

Canonical pooled OOF predictions (`n = 122`: `72` T2+ positives, `50` T1 negatives) and held-out unimodal tests:

| Cohort / Model | `n` | Confusion Matrix `(TP, TN, FP, FN)` | ROC-AUC (95% CI) | Acc (95% CI) | F1 (95% CI) | Prob Mean / Median | Prob SD / Var / IQR |
|---|---:|---|---|---|---|---|---|
| `Proposed 7-Mod (Raw OOF)` | `122` | `(48, 21, 29, 24)` | `0.5286 [0.4228, 0.6340]` | `0.5656 [0.4754, 0.6557]` | `0.6443 [0.5454, 0.7334]` | `0.6179 / 0.8144` | `0.3862 / 0.1491 / 0.7565` |
| `Proposed 7-Mod (Calibrated OOF)` | `122` | `(48, 21, 29, 24)` | `0.5164 [0.4062, 0.6219]` | `0.5656 [0.4754, 0.6557]` | `0.6443 [0.5454, 0.7334]` | `0.5379 / 0.5540` | `0.1398 / 0.0195 / 0.1735` |
| `ConcatFusionNet (OOF)` | `122` | `(42, 20, 30, 30)` | `0.4461 [0.3525, 0.5575]` | `0.5082 [0.4180, 0.5986]` | `0.5833 [0.4823, 0.6753]` | `0.5839 / 0.9336` | `0.4568 / 0.2086 / 0.9756` |
| `LateFusionEnsemble (OOF)` | `122` | `(41, 18, 32, 31)` | `0.5031 [0.3964, 0.6058]` | `0.4836 [0.3934, 0.5738]` | `0.5655 [0.4604, 0.6497]` | `0.5520 / 0.5618` | `0.2852 / 0.0813 / 0.5231` |
| `Clinical WBCD (Test)` | `85` | `(31, 49, 4, 1)` | `0.9882 [0.9581, 1.0000]` | `0.9412 [0.8938, 0.9882]` | `0.9254 [0.8444, 0.9818]` | `0.4303 / 0.1161` | `0.4444 / 0.1975 / 0.9513` |
| `Histopathology IDC (Test)` | `544` | `(223, 216, 56, 49)` | `0.8838 [0.8568, 0.9098]` | `0.8070 [0.7757, 0.8364]` | `0.8094 [0.7725, 0.8426]` | `0.5156 / 0.5465` | `0.3806 / 0.1448 / 0.8352` |
| `Ultrasound BUSI (Test)` | `116` | `(14, 77, 8, 17)` | `0.7689 [0.6750, 0.8556]` | `0.7845 [0.7069, 0.8534]` | `0.5283 [0.3404, 0.6786]` | `0.2505 / 0.1037` | `0.2915 / 0.0850 / 0.3510` |
| `Mammography CBIS (Test)` | `135` | `(7, 72, 4, 52)` | `0.5700 [0.4755, 0.6570]` | `0.5852 [0.4963, 0.6667]` | `0.2000 [0.0768, 0.3334]` | `0.2499 / 0.2190` | `0.1553 / 0.0241 / 0.1922` |
| `Genomic GSE45827 (Test)` | `22` | `(18, 1, 0, 3)` | `1.0000 [1.0000, 1.0000]` | `0.8636 [0.7273, 1.0000]` | `0.9231 [0.8235, 1.0000]` | `0.6009 / 0.5911` | `0.1824 / 0.0333 / 0.2199` |
| `EHR BRCA (Test)` | `48` | `(6, 30, 9, 3)` | `0.6125 [0.3280, 0.8978]` | `0.7500 [0.6250, 0.8750]` | `0.5000 [0.2222, 0.7274]` | `0.4317 / 0.4359` | `0.1145 / 0.0131 / 0.1730` |

*Note:* The archived unified script bootstrap CIs stored in `statistical_validation.csv` for `Proposed 7-Mod Raw` (`[0.4204, 0.6329]` AUC, `[0.4834, 0.6557]` Acc, `[0.5537, 0.7273]` F1) match our independent 1,000-resample RNG seed-42 verification within ≤ `0.009` CI-endpoint rounding variance. Notice also that temperature scaling compresses overconfident extremes (`prob_sd` drops from `0.3862` to `0.1398`; `ECE` drops from `0.3408` to `0.1250`), while fold-specific temperatures (`T ∈ [3.66, 10.00]`) cause minor rank perturbations when pooling raw logits across folds (`OOF AUC 0.5286 -> 0.5164`), leaving binary accuracy/F1 (`0.5656` / `0.6443`) completely invariant.

---

## 3. Paired Inferential Tests: DeLong & McNemar (`statistical_validation.csv`)

Paired significance comparisons of `Proposed 7-Mod` against 12 comparator architectures on exact overlapping TCGA-BRCA patient sets:

| Comparator | `n_paired` | Proposed AUC | Comp AUC | ΔAUC | DeLong $z$ | DeLong $p$-value | McNemar $\chi^2$ | McNemar $p$-value | `(n10, n01)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Exp 2: ConcatFusionNet (7-Mod)` | `122` | `0.5286` | `0.4461` | `+0.0825` | `1.6658` | `0.0958` | `1.0909` | `0.2963` | `(20, 13)` |
| `Exp 3: LateFusionEnsemble (7-Mod)` | `122` | `0.5286` | `0.5031` | `+0.0256` | `0.6014` | `0.5476` | `2.8929` | `0.0890` | `(19, 9)` |
| `Dual: mri_rna_cnv` | `122` | `0.5286` | `0.4600` | `+0.0686` | `1.2176` | `0.2234` | `4.2250` | **`0.0398`** | `(27, 13)` |
| `Dual: histopathology_rna_cnv` | `115` | `0.5150` | `0.4703` | `+0.0447` | `0.6531` | `0.5137` | `1.1667` | `0.2801` | `(25, 17)` |
| `Dual: mri_histopathology` | `115` | `0.5150` | `0.6270` | `-0.1120` | `-1.7319` | `0.0833` | `0.3902` | `0.5322` | `(18, 23)` |
| `Dual: mri_ehr` | `47` | `0.5056` | `0.6165` | `-0.1109` | `-1.5358` | `0.1246` | `0.5625` | `0.4533` | `(6, 10)` |
| `Dual: histopathology_ehr` | `41` | `0.4650` | `0.6250` | `-0.1600` | `-1.7122` | `0.0869` | `0.0000` | `1.0000` | `(6, 7)` |
| `Dual: rna_cnv_ehr` | `47` | `0.5056` | `0.6147` | `-0.1090` | `-1.0187` | `0.3083` | `0.2667` | `0.6056` | `(6, 9)` |
| `Unimodal: tcga_mri` | `122` | `0.5286` | `0.6522` | `-0.1236` | `-2.0461` | **`0.0407`** | `2.3256` | `0.1273` | `(16, 27)` |
| `Unimodal: tcga_svs` | `115` | `0.5150` | `0.4790` | `+0.0360` | `0.4739` | `0.6356` | `0.0702` | `0.7911` | `(30, 27)` |
| `Unimodal: tcga_rna_cnv_331` | `122` | `0.5286` | `0.4825` | `+0.0461` | `0.8028` | `0.4221` | `0.0000` | `1.0000` | `(19, 18)` |
| `Unimodal: tcga_ehr_33` | `47` | `0.5056` | `0.7331` | `-0.2274` | `-2.9006` | **`0.0037`** | `1.5625` | `0.2113` | `(5, 11)` |

**Critical Scientific Findings:**
1. Against unified 7-modality baselines (`n=122`), `Proposed 7-Mod` yields higher point AUC (`+0.0825` vs Concat, `+0.0256` vs LateFusion) and favorable prediction correctness asymmetries (`n10=20` vs `n01=13`, `n10=19` vs `n01=9`), but DeLong $p$-values (`0.0958`, `0.5476`) confirm insufficient statistical power at `n=122`.
2. Against `Dual: mri_rna_cnv`, Proposed achieves statistically significant McNemar classification improvement ($\chi^2=4.225$, $p=0.0398$, `27` vs `13` unique correct predictions).
3. Dedicated unimodal specialists on stronger individual signals (`tcga_mri`: `0.6522`, DeLong $p=0.0407$; `tcga_ehr_33` on `n=47`: `0.7331`, DeLong $p=0.0037$) significantly outperform universal 7-modality T-stage pooling when high-noise genomic CNV profiles are included — underscoring that unifying noisy + sparse cohorts trades peak specialization on structured clinical EHR/MRI subsets for universal missing-modality inference flexibility.

---

## 4. Monte Carlo Uncertainty & Faithfulness Statistics (`n = 122`)

- **MC Dropout (`M = 20` stochastic passes):** `mc_std` mean `0.1194`, median `0.1046`, SD `0.0994`, variance `0.0099`, IQR `0.1682` (range `0.0037 – 0.3461`); `predictive_entropy` mean `0.3705`, median `0.3670`, SD `0.2212`, IQR `0.4264`; `mutual_information` mean `0.0670`, median `0.0402`, SD `0.0752`, IQR `0.0911`.
- **Clinical Triage Stratification:** `Tier 1 Auto-Report` (`n=26`, `21.31%`, Cal Acc `50.0%`, `mc_std 0.0224`, entropy `0.1229`); `Tier 2 Standard Review` (`n=39`, `31.97%`, Cal Acc `61.54%`, `mc_std 0.0600`, entropy `0.2546`); `Tier 3 Escalate Uncertain` (`n=57`, `46.72%`, Cal Acc `56.14%`, `mc_std 0.2044`, entropy `0.5628`).
- **Causal Attention Faithfulness:** Dropping `w_max` causes mean `|ΔP| = 0.3049` (`SD = 0.2949`, `median = 0.2066`, `36.07%` prediction flips), whereas dropping `w_min` causes mean `|ΔP| = 0.0115` (`SD = 0.0236`, `median = 0.0030`, `0.82%` prediction flips).
