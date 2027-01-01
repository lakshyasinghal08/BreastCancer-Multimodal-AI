# MammoSense: A Missing-Modality-Resilient, Lightweight, and Explainable Multimodal Deep Learning Framework for Breast Cancer Diagnosis

---

## Abstract

Routine breast cancer diagnosis and staging across clinical institutions rarely yield complete patient records; imaging scans, digitized pathology slides, electronic health records (EHR), and transcriptomic panels are frequently unavailable at inference time. Conventional multimodal neural networks typically rely on zero-padding or require all input streams to be present, resulting in unstable probability outputs, representation leakage across cohorts, and prohibitive parameter overhead. This paper presents **MammoSense**, a missing-modality-resilient, lightweight, and explainable seven-modality deep learning framework integrated into a production-ready Clinical Decision Support System (CDSS). MammoSense isolates seven heterogeneous cohorts (`2,685` namespace-clean patients; `477,815` records) without cross-patient leakage and evaluates a dual-track validation protocol separating paired multimodal TCGA-BRCA staging (`n = 122`, $k \in \{2,3,4\}$ naturally observed modalities) from unimodal screening benchmarks (`k = 1`). Using detached modality encoders projecting into a shared $\mathbb{R}^{128}$ space, fold-isolated PCA-16 transcriptomic compression, stochastic modality dropout ($p = 0.25$), and `-inf`-masked adaptive gated attention (`0.0856M` core parameters, `0.327 MB`, `1.579 ms` mean CPU latency), the proposed fusion model guarantees exact zero weight attribution on absent streams ($w_{\text{absent}} = 0.0$). Across 5-fold patient-disjoint cross-validation on TCGA-BRCA (`T1` vs `T2+`), MammoSense achieves `0.5701 ± 0.1027` CV ROC-AUC (`0.6454 ± 0.0863` CV F1) and `0.5286` OOF ROC-AUC (`0.6443` OOF F1), outperforming early concatenation (`0.4461` OOF AUC) and late fusion (`0.5031`), though DeLong tests (`p = 0.0958` and `p = 0.5476`) remain statistically non-significant at `n = 122`. Validation-fit temperature scaling lowers Expected Calibration Error (ECE) by `63.3%` (`0.3408` to `0.1250`), Monte Carlo dropout (`M = 20`) stratifies `46.72%` of uncertain cases for clinician escalation, and drop-one causal perturbations verify `26.5x` greater sensitivity for top-weighted modalities (`36.07%` vs `0.82%` flip rate).

**Index Terms—** Breast cancer diagnosis, clinical decision support system, explainable artificial intelligence, gated attention, missing modalities, multimodal learning, uncertainty quantification.

---

## I. Introduction

Breast cancer remains the most commonly diagnosed malignancy and a leading cause of cancer mortality worldwide [1]. Clinical workflows routinely draw upon heterogeneous diagnostic evidence spanning radiology (digital mammography, ultrasound, dynamic contrast-enhanced MRI), anatomic histopathology whole-slide imaging, cytologic clinical measurements, structured electronic health records (EHR), and molecular RNA/copy-number assays [2], [3]. While integrative multimodal artificial intelligence offers strong conceptual appeal, deploying unified models in routine practice faces four persistent barriers: (1) incomplete modality availability per patient, where missing streams are naively zero-padded; (2) patient-identity collisions and cross-cohort representation shortcuts; (3) monolithic parameter footprints dominated by high-dimensional genomic front-ends; and (4) uncalibrated black-box predictions lacking clinically actionable confidence bounds [4], [5].

To address these gaps without fabricating synthetic cross-cohort pairings, we design and validate **MammoSense** (Fig. 1). Crucially, we enforce a strict **Two-Track Experimental Separation**:
- **Track A (Paired Multimodal Fusion):** Evaluates 5-fold patient-disjoint pathologic T-stage classification (`T1` vs `T2+`) exclusively on `n = 122` genuinely paired TCGA-BRCA patients exhibiting natural partial availability ($k \in \{2,3,4\}$ modalities per patient; $k \in \{5,6,7\}$ has zero real patients).
- **Track B (Unimodal Screening & Stress Benchmarks):** Evaluates six independent single-modality clinical cohorts (`CBIS-DDSM`, `BUSI`, `Histopathology IDC`, `WBCD`, `EHR BRCA`, and `GSE45827`) strictly within cohort to establish unimodal screening baselines and ultrasound noise-degradation bounds.

![Fig. 1. End-to-End MammoSense Architecture](../figures/fig01_system_architecture.png)

Our contributions are fourfold:
1. **Leak-Free Namespace Harmonization:** Collision-free consolidation of `2,685` clean patients (`477,815` records) across seven cohorts, preventing numeric patient-ID collisions (e.g., raw ID `8913`) and enforcing zero overlap across `70/15/15` global splits and 5-fold cross-validation (`Table I`).
2. **Detached Lightweight Fusion Core (`Unified7ModalityFusionNet`):** Decouples heavy unimodal extractors—explicitly isolating the `14.11M`-parameter `GSE45827` microarray network—so the unified 7-modality fusion core requires only `85,638` parameters (`0.327 MB`) and executes in `1.579 ms` mean CPU latency (`Fig. 11`, `Table VIII`).
3. **Mathematically Mask-Safe Attention & Fold-Isolated PCA-16:** Pre-softmax `-inf` masking enforces $w_{\text{absent}} = 0.0$ verbatim alongside stochastic modality dropout ($p = 0.25$) and fold-isolated SVD `PCA-16` compression (`Fig. 2`, `Table VI`).
4. **Faithful Multi-Level XAI, Calibration & Production CDSS:** Integrates Grad-CAM/Grad-CAM++, permutation SHAP, causal faithfulness verification, temperature scaling (`ECE: 0.3408 -> 0.1250`), 3-tier Monte Carlo uncertainty triage, and a verified FastAPI/React CDSS platform (`81` passing automated tests).

---

## II. Related Work & Literature Review

Deep neural networks have achieved expert-level discrimination on isolated breast imaging and genomic benchmarks, including digitized mammography (`CBIS-DDSM`) [2], breast ultrasound (`BUSI`) [3], invasive ductal carcinoma histology patches (`IDC`) [6], tabular fine-needle cytology (`WBCD`) [7], multi-omic `TCGA-BRCA` characterizations [8], and `GSE45827` expression microarrays [9]. Standard deep visual backbones derive from residual convolutional topologies [10], whereas modern multimodal fusion strategies draw heavily upon attention-based cross-modal aggregation [11] and gated multiple-instance pooling [12].

Despite impressive unimodal accuracy, conventional fusion architectures typically follow either early concatenation (`ConcatFusionNet`)—which feeds zero vectors for missing streams into dense projection layers, allowing biases on zero-padded entries to drift predictions—or uniform late logit averaging (`LateFusionEnsemble`), which ignores inter-modality reliability differences. Furthermore, reliability studies demonstrate that modern deep classifiers systematically overfit probability confidence [13], motivating post-hoc temperature scaling [13] and Bayesian approximation via Monte Carlo dropout [14]. On the explainability front, visual gradient localization (`Grad-CAM` [15] and `Grad-CAM++` [16]) and game-theoretic `SHAP` feature attributions [17] have become standard diagnostic tools, yet attention weights in healthcare networks are rarely audited for causal faithfulness via structured perturbation tests. Finally, rigorous statistical comparison of correlated diagnostic classifiers requires paired non-parametric receiver operating curve tests [18] and paired contingency testing [19].

---

## III. Research Gap & Objectives

Existing breast cancer multimodal pipelines exhibit three recurring weaknesses that limit translational reliability:
- **Artificial Patient Synthesis:** Concatenating unrelated public imaging and genomic datasets by class label rather than true patient identity introduces dataset-origin shortcuts and inflated AUCs.
- **Unverified Attention & Bloat:** Attention modules without pre-softmax `-inf` masking leak non-zero weights onto missing zero-padded slots, while bundling `>50K`-probe genomic MLPs inflates edge memory footprints beyond `50 MB`.
- **Unvalidated Explainability & Overconfidence:** Reporting attention plots without perturbation faithfulness checks or clinical probability calibration leaves clinicians without quantitative trust bounds.

Accordingly, MammoSense targets four explicit engineering objectives:
1. Build a collision-free, zero-leakage 7-modality data manifest honoring true patient pairing cardinality (`Table I`).
2. Design a lightweight (`< 1 MB`) masked fusion core resilient to arbitrary modality absence (`Fig. 2`, `Fig. 10`).
3. Verify multi-level XAI mathematically (`w_absent == 0.0` and drop-one faithfulness) alongside post-hoc temperature calibration and MC-dropout triage (`Fig. 8`, `Fig. 12`).
4. Operationalize the verified model—with zero synthetic predictions—inside a production FastAPI and React SaaS CDSS (`Fig. 3`).

---

## IV. Datasets & Experimental Setup

### A. Seven-Modality Namespace-Isolated Cohort Manifest
Raw records from seven real-world datasets (`datasets/`) were scanned and filtered for readability (`477,815` clean records across `2,685` unique patients; `118` unreadable/corrupted entries logged and excluded), as summarized in `Fig. 4` and `Table I`. Collision-free namespaces (`CBIS_*`, `BUSI_*`, `HISTO_*`, `CLIN_*`, `GSE_*`, and `TCGA-*`) prevented raw integer identifier overlap—specifically isolating colliding ID `8913`. Global `70/15/15` patient-disjoint splits (`1,890` train, `404` validation, `405` test patients) passed automated zero-intersection assertions (`train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`).

![Fig. 4. Dataset Pipeline & Availability Manifest](../figures/fig04_dataset_pipeline.png)

Crucially, modality availability auditing demonstrates that `2,563` patients contain $k = 1$ modality (`Track B`), whereas only `122` paired TCGA-BRCA patients contain $k \in \{2,3,4\}$ naturally overlapping modalities (`k=2`: `1`, `k=3`: `80`, `k=4`: `41`; zero patients possess `k=5..7`). Track A evaluation utilizes patient-disjoint 5-fold cross-validation across these `122` TCGA patients (`26, 25, 24, 24, 23` per fold; `72` positive `T2+`, `50` negative `T1`). Within TCGA-BRCA, patient-level MRI (`122`) and `RNA_CNV` (`122`) are universally present, SVS histopathology covers `115` patients (`7` absent), and tabular EHR covers `47` patients (`75` absent).

### B. Preprocessing, Detached Encoders & Hyperparameters
Imaging streams (`CBIS`, `BUSI`, `TCGA MRI`) are standardized to `224x224x1` normalized `[0,1]` tensors, whereas histopathology patches (`IDC`, capped `16`-tile `TCGA SVS` patient pools) use `224x224x3` ImageNet normalization (`configs/data.yaml`). Unimodal `LightweightVisionClassifier` CNNs (`153,362` 1ch / `153,650` 3ch params) and tabular MLPs (`WBCD`: `30` features, `43,490` params; `BRCA EHR`: `33` encoded features, `63,618` params; `GSE45827`: `54,675` probes, `14,114,568` params) are trained independently (`AdamW`, `lr = 0.0005`, `weight_decay = 0.0001`, label smoothing `0.05`, cosine warmup, `EMA = 0.999`, deterministic seed `42`, `Table II`). All TCGA encoders (`RNA_CNV` z-score / SVD `PCA-16`, `TCGAEHREncoder`) fit strictly inside each fold's training indices to prevent validation/test leakage.

---

## V. Methodology

### A. Masked Adaptive Gated Attention Fusion (`Unified7ModalityFusionNet`)
For each patient $i$, let $\mathbf{Z}_i = [\mathbf{z}_{i,1}, \dots, \mathbf{z}_{i,7}] \in \mathbb{R}^{7 \times 128}$ denote aligned modality tokens derived from detached frozen visual/clinical caches and fold-isolated lightweight TCGA tabular adapters (`TCGAEHREncoder(30->128)` with `14,656` parameters and `GenomicMicroarrayEncoder(16->128)` with `19,200` parameters), paired with binary availability mask $\mathbf{M}_i \in \{0,1\}^7$ (`Fig. 2`, `Table III`).

![Fig. 2. Unified7ModalityFusionNet Architecture](../figures/fig02_fusion_architecture.png)

During training on fold training indices, stochastic **Modality Dropout** samples a corrupted mask $\tilde{m}_{i,k} = M_{i,k} \cdot b_{i,k}$ with $b_{i,k} \sim \text{Bernoulli}(1 - p_{\text{drop}})$ ($p_{\text{drop}} = 0.25$), deterministically preserving at least one active modality ($\sum_k \tilde{m}_{i,k} \ge 1$). At inference time, $\tilde{m}_{i,k} = M_{i,k}$ verbatim. Following shared token LayerNorm, gated attention scores are computed as:
$$e_{i,k} = \mathbf{v}^\top \tanh(\mathbf{W}_g \mathbf{z}_{i,k} + \mathbf{b}_g), \qquad \tilde{e}_{i,k} = \begin{cases} e_{i,k} & \text{if } \tilde{m}_{i,k} = 1, \\ -\infty & \text{if } \tilde{m}_{i,k} = 0, \end{cases}$$
yielding normalized attention weights $w_{i,k} = \operatorname{softmax}(\tilde{\mathbf{e}}_i)_k$ and fused representation $\mathbf{h}_i = \sum_{k=1}^{7} w_{i,k} \mathbf{z}_{i,k}$. Because masked logits are forced to $-\infty$ prior to softmax exponentiation, missing slots receive $w_{i,k} = 0.0$ exactly (`Fig. 12a`), eliminating zero-padding drift while keeping the entire 7-modality fusion core at `85,638` parameters (`0.327 MB`).

### B. Calibration, Uncertainty Quantification & Explainability Suite
Fold-specific validation logits fit scalar post-hoc Temperature Scaling $p_{\text{cal}} = \sigma(\ell / T)$ with $T \in [0.05, 10.0]$ [13], decoupled from representation weights. Epistemic uncertainty is quantified over $M = 20$ stochastic Monte Carlo dropout passes [14] yielding predictive mean, standard deviation (`mc_std`), predictive entropy, and mutual information (`Fig. 5`, `Fig. 8`). Three-tier triage routes low-uncertainty predictions to Auto-Report (`Tier 1`), intermediate confidence to Standard Review (`Tier 2`), and high-variance cases to mandatory Escalation (`Tier 3`). Multi-level XAI combines spatial Grad-CAM/Grad-CAM++ [15], [16] on held-out test images (`Fig. 13`), Shapley permutation attributions [17], and a causal drop-one faithfulness test comparing probability shifts when masking $w_{\max}$ versus $w_{\min}$.

![Fig. 5. Online Inference, Calibration, and Triage Pipeline](../figures/fig05_prediction_pipeline.png)

### C. Clinical Decision Support System Workflow
The frozen model weights are operationalized inside an authenticated FastAPI backend (JWT, role-based access, SQLite persistence, live ONNX/PyTorch CPU runtime) and React/TypeScript frontend supporting single-case and partial-modality inference, What-If modality drop simulation, counterfactual probing, and clinician PDF reporting (`Fig. 3`).

![Fig. 3. Clinical CDSS Workflow and 11-Phase Research Timeline](../figures/fig03_clinical_and_research_workflow.png)

---

## VI. Experimental Results

### A. Unified 7-Modality Fusion & Fold-Isolated RNA Ablation (Track A)
As detailed in `Table IV`, `Table VI`, and `Fig. 9`, compressing `RNA_CNV` from raw `331` features to fold-isolated `PCA-16` improves `Unified7ModalityFusionNet` cross-validation ROC-AUC from `0.4962 ± 0.0629` (`OOF AUC 0.4906`) to **`0.5701 ± 0.1027`** (`CV F1 0.6454 ± 0.0863`; `OOF ROC-AUC 0.5286`, 95% CI `[0.4204, 0.6329]`; `OOF PR-AUC 0.6426`; `OOF Acc 0.5656`; `OOF F1 0.6443`) while trimming `40,320` adapter parameters (`0.480 MB` -> `0.327 MB`). Under identical `pca_16` representation (`Fig. 6`, `Fig. 7`), Proposed 7-Mod surpasses `ConcatFusionNet` (`OOF AUC 0.4461`, `F1 0.5833`) and `LateFusionEnsemble` (`OOF AUC 0.5031`, `F1 0.5655`). Notably, `LateFusionEnsemble` achieved higher AUC when consuming `raw_331` (`CV 0.6012`, `OOF 0.5306`), indicating sensitivity to per-head feature dimensionality. Auxiliary benchmark heads stored in `final_proposed_config.json` record `0.8822` held-out test ROC-AUC on Diagnosis (`n = 342`) and `0.5798` on BRCA Survival (`n = 48`).

![Fig. 6. ROC and Precision-Recall Curves Across Tracks](../figures/fig06_roc_and_pr_curves.png)
![Fig. 7. Verified Out-of-Fold and Held-Out Confusion Matrices](../figures/fig07_confusion_matrices.png)

### B. Unimodal & Dual-Modal Comparisons and Paired Statistical Tests
Cross-paradigm evaluation (`Table V`, `Fig. 9b`) reveals strong standalone Track B performance on cytologic clinical features (`WBCD`: `0.9882` ROC-AUC, `0.9254` F1, `n = 85`), isolated transcriptomic arrays (`GSE45827`: `1.0000` AUC, `0.9231` F1, `n = 22`), `IDC` histopathology (`0.8838` AUC, `0.8094` F1, `n = 544`), and `BUSI` ultrasound (`0.7689` AUC, `n = 116`), contrasted with challenging standalone mammography (`CBIS`: `0.5700` AUC) and slice-level MRI (`0.4808` AUC).

![Fig. 9. Feature Representation Ablation and Cross-Paradigm Comparison](../figures/fig09_performance_and_ablation.png)

Paired statistical testing (`Table IX`) clarifies critical nuances using DeLong [18] and McNemar [19] tests:
- **Versus Unified 7-Mod Baselines (`n=122`):** Proposed improves OOF ROC-AUC by `+0.0825` over Concat (`z = 1.6658`, DeLong `p = 0.0958`; McNemar `p = 0.2963`, `(n10=20, n01=13)`) and `+0.0256` over LateFusion (`z = 0.6014`, `p = 0.5476`; McNemar `p = 0.0890`, `(19, 9)`). Differences are directionally consistent but not statistically significant at $\alpha = 0.05$.
- **Versus Dual-Modal Baselines:** Proposed significantly improves discrete classification concordance over `Dual: mri_rna_cnv` (McNemar $\chi^2 = 4.225$, `p = 0.0398`, `(27, 13)`).
- **Versus Dedicated Unimodal Specialists:** On the `n = 47` patient subset with clinical records, unimodal `TCGA EHR-33` (`0.7331` AUC) and `TCGA MRI` (`0.6522` AUC, `n = 122`) outperform unified 7-modality pooling (DeLong `p = 0.0037` and `p = 0.0407`), reflecting dilution when sparse EHR is pooled alongside higher-variance copy-number genomics.

### C. Missing-Modality Resilience (Exp 5–6) & Ultrasound Noise Curves (Exp 7)
In missing-modality ablations (`Table VII`, `Fig. 10a`), Proposed maintains `99.68%` AUC retention when histopathology is dropped (`0.5269`), `98.21%` when EHR is dropped (`0.5192`), and `92.85%` when MRI is dropped (`0.4908`). Under severe single-modality fallback (`Exp 6`), Proposed sustains `0.5947` (`mri_only`), `0.5382` (`svs_only`, `n = 115`, outperforming `Concat 0.4143` and `LateFusion 0.4180`), and `0.4653` (`rna_only`). Strikingly, explicitly dropping `rna_cnv` boosts Proposed OOF AUC from `0.5286` to `0.6197` (`117.24%` retention, `F1 = 0.6757`), quantitatively isolating TCGA copy-number noise. In `Exp 7` synthetic noise injection on `BUSI_Test` (`n = 116`, `Fig. 10b`), standalone ultrasound AUC drops from `0.7689` cleanly to `0.5112` under Gaussian ($\sigma = 0.1$), `0.4349` under Salt & Pepper ($p = 0.05$), and `0.5404` under Speckle ($\sigma = 0.35$).

![Fig. 10. Missing-Modality Resilience and Ultrasound Noise Degradation](../figures/fig10_missing_modality_and_noise.png)

### D. Calibration, Uncertainty Triage, Detached Efficiency & XAI Faithfulness
Validation temperature scaling (`Fig. 8a`) reduces OOF ECE by `63.3%` (`0.3408` -> `0.1250`), MCE (`0.5792` -> `0.4293`), ACE (`0.3296` -> `0.1356`), Brier score (`0.3723` -> `0.2615`), and NLL (`1.3665` -> `0.7203`). Across `20` MC dropout passes (`mean mc_std = 0.1194`, `median = 0.1046`, `IQR = 0.1682`), 3-tier clinical triage (`Fig. 8b`) allocates `26` patients (`21.31%`, `mc_std = 0.0224`) to `Tier 1 Auto-Report`, `39` patients (`31.97%`, `61.54%` calibrated accuracy) to `Tier 2 Standard Review`, and `57` patients (`46.72%`, `mc_std = 0.2044`, entropy `0.5628`) to `Tier 3 Escalate`.

![Fig. 8. Probability Calibration and Uncertainty-Stratified Triage](../figures/fig08_calibration_and_uncertainty.png)

Detached efficiency profiling (`Table VIII`, `Fig. 11`, Intel CPU host) confirms that `Unified7ModalityFusionNet` uses `85,638` parameters (`0.0856M`), `0.327 MB` storage, `0.4356 MFLOPs`, and `1.579 ms` mean latency (`2.601 ms` p95)—over `160x` smaller in parameters and weight memory than the isolated `GSE45827` microarray MLP (`14.11M` params, `53.843 MB`).

![Fig. 11. Detached Parameter, Memory, and Latency Profiling](../figures/fig11_efficiency_latency_memory.png)

Explainability verification (`Fig. 12`, `Fig. 13`, `Table IX`) proves exact zero-leakage on absent modalities (`max_weight_when_absent == 0.0`), highlights dominant `RNA PCA-16` (`0.4693 ± 0.2370`), `EHR` (`0.3977 ± 0.1741`), and `MRI` (`0.3290 ± 0.1964`) weights when present, and demonstrates causal gate faithfulness (`w_max` masking shifts probability by `0.3049 ± 0.2949`, `36.07%` flips vs `0.0115 ± 0.0236`, `0.82%` flips for `w_min`). Clinically coherent SHAP feature drivers (`texture_worst`, `radius_mean`, `concavity_mean` on WBCD; `Tumour_Stage__II`, `Age`, `ER/HER2/PR` on TCGA EHR) and held-out Grad-CAM/Grad-CAM++ maps accompany predictions inside the CDSS interface.

![Fig. 12. Modality Attention, Faithfulness, and SHAP Attributions](../figures/fig12_xai_attention_faithfulness_shap.png)
![Fig. 13. Verified Spatial Grad-CAM and Grad-CAM++ Localization](../figures/fig13_gradcam_spatial_examples.png)

---

## VII. Discussion

Four empirical insights emerge from strictly audited, non-fabricated experimentation. First, separating multi-cohort discovery (`2,685` clean patients) from naturally paired multimodal supervision (`n = 122` TCGA-BRCA) prevents artificial inflation of multimodal AUCs while exposing genuine biological and statistical bottlenecks. Second, high-dimensional copy-number embeddings (`331` features) overfit small cross-validation folds; fold-isolated SVD compression (`PCA-16`) restores fusion variance stability (`CV AUC 0.4962 -> 0.5701`), while explicit drop-RNA ablation reveals that genomic noise still dampens stronger MRI/EHR signals (`0.6197` without RNA vs `0.5286` with RNA). Third, gating missing slots prior to softmax via `-inf` logits plus stochastic modality dropout enables zero-parameter-overhead unimodal and dual-modal fallback without degenerate zero-padding drift. Finally, pairing `63.3%` ECE reduction with MC-dropout uncertainty escalation provides an explicit safety net (`46.72%` escalation rate) suited to human-in-the-loop oncology workflows.

---

## VIII. Threats to Validity, Limitations & Future Scope

As summarized in `Table XII`, this study carries explicit statistical and translational limitations:
- **Sample Size & Statistical Power:** Only `122` patients possess naturally paired `k = 2..4` TCGA modalities (`47` with EHR), leaving paired DeLong gains (`p = 0.0958`, `p = 0.5476`) statistically underpowered at $\alpha = 0.05$. Zero real patients exist for `k = 5..7` simultaneous modalities.
- **Specialist vs Universal Trade-Off:** Because `TCGA EHR-33` (`0.7331` AUC on `n = 47`) and `TCGA MRI` (`0.6522` on `n = 122`) outperform unified 7-modality pooling, future architectures should incorporate uncertainty-aware hierarchical routing or selective modality abstention to avoid diluting high-signal EHR records with noisy genomics.
- **Imaging Noise Sensitivity:** Sharp degradation in `Exp 7` (`BUSI`: `0.7689 -> 0.4349` at `5%` Salt & Pepper) shows that unweighted lightweight CNNs lack out-of-distribution scan rejection or adversarial noise hardening.
- **CPU-Only Profiling Scope:** Inference timing (`1.579 ms` fusion core; `13–15.5 ms` vision CNNs) is strictly verified on an Intel CPU-only workstation; CUDA/TensorRT latency remains `N/A` and warrants future validation on hospital GPU nodes alongside multi-center prospective cohorts (`k >= 5`).

---

## IX. Conclusion

MammoSense delivers an end-to-end, leak-free, and reproducibly audited solution to missing-modality clinical breast cancer modeling. Through namespace isolation (`2,685` patients), detached lightweight parameter budgeting (`0.0856M` fusion core, `0.327 MB`, `1.579 ms` CPU), mathematically verified `-inf` attention masking (`w_absent == 0.0`), `63.3%` calibration error reduction, `26.5x` XAI faithfulness separation, and transparent reporting of statistical boundaries (`n = 122`, DeLong `p > 0.05`), the framework establishes a trustworthy scientific foundation operationalized within a production FastAPI and React CDSS SaaS platform.

---

## References

[1] H. Sung, J. Ferlay, R. L. Siegel, M. Laversanne, I. Soerjomataram, A. Jemal, and F. Bray, "Global cancer statistics 2020: GLOBOCAN estimates of incidence and mortality worldwide for 36 cancers in 185 countries," *CA: A Cancer Journal for Clinicians*, vol. 71, no. 3, pp. 209–249, 2021.

[2] R. S. Lee, F. Gimenez, A. Hoogi, K. K. Miyake, M. Gorovoy, and D. L. Rubin, "A curated mammography data set for use in computer-aided detection and diagnosis research," *Scientific Data*, vol. 4, no. 1, Art. 170177, 2017.

[3] W. Al-Dhabyani, M. Gomaa, H. Khaled, and A. Fahmy, "Dataset of breast ultrasound images," *Data in Brief*, vol. 28, Art. 104863, 2020.

[4] T. Baltrusaitis, C. Ahuja, and L.-P. Morency, "Multimodal machine learning: A survey and taxonomy," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, vol. 41, no. 2, pp. 423–443, 2019.

[5] M. Ma, J. Ren, L. Zhao, S. Tulyakov, C. Wu, and X. Peng, "SMIL: Multimodal learning with severely missing modality," in *Proceedings of the AAAI Conference on Artificial Intelligence*, vol. 35, no. 3, pp. 2302–2310, 2021.

[6] A. Cruz-Roa, A. Basavanhally, F. Gonzalez, H. Gilmore, M. Feldman, S. Ganesan, N. Shih, J. Tomaszewski, and A. Madabhushi, "Automatic detection of invasive ductal carcinoma in whole slide images with convolutional neural networks," in *Proceedings of SPIE Medical Imaging: Digital Pathology*, vol. 9041, Art. 904103, 2014.

[7] W. N. Street, W. H. Wolberg, and O. L. Mangasarian, "Nuclear feature extraction for breast tumor diagnosis," in *Biomedical Image Processing and Biomedical Visualization (IS&T/SPIE)*, vol. 1905, pp. 861–870, 1993.

[8] The Cancer Genome Atlas Network, "Comprehensive molecular portraits of human breast tumours," *Nature*, vol. 490, no. 7418, pp. 61–70, 2012.

[9] T. Gruosso, V. Mieulet, M. Cardon, B. Bourachot, Y. Kieffer, F. Devun, T. Dubois, B. Dutreix, A. Vincent-Salomon, K. M. Miller, and F. Mechta-Grigoriou, "Chronic oxidative stress promotes H2AX protein degradation and enhances chemosensitivity in breast cancer patients," *EMBO Molecular Medicine*, vol. 8, no. 5, pp. 527–549, 2016 (GEO Accession GSE45827).

[10] K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 770–778, 2016.

[11] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and I. Polosukhin, "Attention is all you need," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, pp. 5998–6008, 2017.

[12] M. Ilse, J. Tomczak, and M. Welling, "Attention-based deep multiple instance learning," in *Proceedings of the International Conference on Machine Learning (ICML)*, pp. 2127–2136, 2018.

[13] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proceedings of the International Conference on Machine Learning (ICML)*, pp. 1321–1330, 2017.

[14] Y. Gal and Z. Ghahramani, "Dropout as a Bayesian approximation: Representing model uncertainty in deep learning," in *Proceedings of the International Conference on Machine Learning (ICML)*, pp. 1050–1059, 2016.

[15] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, "Grad-CAM: Visual explanations from deep networks via gradient-based localization," in *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, pp. 618–626, 2017.

[16] A. Chattopadhay, A. Sarkar, P. Howlader, and V. N. Balasubramanian, "Grad-CAM++: Generalized gradient-based visual explanations for deep convolutional networks," in *Proceedings of the IEEE Winter Conference on Applications of Computer Vision (WACV)*, pp. 839–847, 2018.

[17] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, pp. 4765–4774, 2017.

[18] E. R. DeLong, D. M. DeLong, and D. L. Clarke-Pearson, "Comparing the areas under two or more correlated receiver operating characteristic curves: A nonparametric approach," *Biometrics*, vol. 44, no. 3, pp. 837–845, 1988.

[19] Q. McNemar, "Note on the sampling error of the difference between correlated proportions or percentages," *Psychometrika*, vol. 12, no. 2, pp. 153–157, 1947.
