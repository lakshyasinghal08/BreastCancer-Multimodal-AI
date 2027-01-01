# Independent IEEE Peer-Review Quality Audit Report (Module 8)

**Reviewer Role:** IEEE Transactions on Medical Imaging / Medical Image Analysis Associate Reviewer  
**Submission Evaluated:** *MammoSense: A Missing-Modality-Resilient, Lightweight, and Explainable Multimodal Deep Learning Framework for Breast Cancer Diagnosis* (`docs/research/IEEE_MANUSCRIPT.md`)  
**Decision Recommendation (Pre-Submission):** **Minor-to-Moderate Revision / Accept with Transparent Caveats Emphasized**

---

## 1. Strengths & Verified Rigor
1. **Uncompromising Scientific Honesty (Zero Fabrication):** Unlike many multi-dataset medical AI papers that silently fabricate multimodal samples by random class-matched pairing across CBIS-DDSM, BUSI, WBCD, and GSE45827, MammoSense explicitly enforces a two-track evaluation boundary and openly discloses that only `n = 122` TCGA-BRCA patients share genuine $k \in \{2,3,4\}$ modalities (zero patients at $k \in \{5,6,7\}$).
2. **Methodological Hygiene Against Leakage:** Namespace collision resolution (e.g., ID `8913`), zero-intersection patient splits (`train ∩ val = 0`, `train ∩ test = 0`, `val ∩ test = 0`), and strictly inside-fold SVD fitting for `PCA-16` represent gold-standard reproducibility.
3. **Exact Architectural Guarantees:** Mathematically forcing `-inf` before softmax achieves verbatim `max_weight_when_absent == 0.0` on absent modalities (`n_absent=75` EHR, `n_absent=7` histopathology), verified empirically and coupled with causal drop-one faithfulness (`26.5×` differential `|ΔP|`).
4. **Full Calibration & Uncertainty Discipline:** Reducing ECE from `0.3408` to `0.1250` via validation-fit temperature scaling and allocating `46.72%` of uncertain cases (`mc_std = 0.2044`) to mandatory clinical escalation provides actionable safety controls.

---

## 2. Weak Sections & Honest Statistical Gaps (Critical Findings)
1. **Weak Multimodal Statistical Power on Track A (`n = 122`):** While `Proposed 7-Mod` (`0.5286` OOF ROC-AUC, `0.5701 ± 0.1027` CV AUC) outperforms `ConcatFusionNet` (`0.4461`) and `LateFusionEnsemble` (`0.5031`), DeLong tests yield `p = 0.0958` and `p = 0.5476`. Reviewers will reject any claim of "statistically significant superiority" over 7-modality baselines; the manuscript must keep its conservative framing ("directionally superior, not statistically significant at α=0.05").
2. **Unimodal Specialist Outperformance (`TCGA EHR-33`: `0.7331`, `TCGA MRI`: `0.6522`):** Unified pooling across four heterogeneous streams yields lower AUC (`0.5286`) than dedicated EHR (`p = 0.0037` on `n = 47`) and MRI (`p = 0.0407` on `n = 122`) models, largely because `RNA_CNV` introduces high-variance noise (`drop_rna_cnv` improves Proposed AUC from `0.5286` to `0.6197`). This is candidly analyzed in Sections VI-B, VI-C, and VIII.
3. **Unimodal Mammography (`CBIS-DDSM`) Recall Collapse (`0.1186`):** At threshold `0.50`, the standalone CBIS-DDSM CNN exhibits `0.9474` specificity but `0.1186` sensitivity (`F1 = 0.2000`, `AUC = 0.5700`), reflecting conservative decision calibration and small `224×224` full-image resolution for subtle microcalcifications.
4. **Tier-1 Auto-Report Calibration Accuracy (`50.0%` on `n = 26`):** Although `Tier 1` exhibits the lowest epistemic spread (`mc_std = 0.0224`), its T-stage accuracy (`50.0%`) highlights that low variance on weak biological signals (`AUC ~0.53`) does not imply infallible clinical certainty; Tier-1 autonomy requires stronger multimodal discrimination before clinical sign-off without oversight.
5. **Sequential Citation & Figure-Reference Consistency:** Checked programmatically (`[1]`–`[19]` ascending on first appearance, `Fig. 1`–`Fig. 13`, `Table I`–`Table XII`) with zero orphaned references or unverified metrics.

---

## 3. Targeted Reviewer Action Items (Resolved vs Deferred)
- **[RESOLVED IN MANUSCRIPT]** Explicitly separate Track A (`n = 122` paired T-stage) and Track B (unimodal cohorts) in Abstract, Intro, Tables, and Discussion.
- **[RESOLVED IN MANUSCRIPT]** Report both positive gains (`ECE -63.3%`, `w_absent == 0.0`, `McNemar p = 0.0398` vs `mri_rna_cnv`) AND unfavorable comparisons (`DeLong p = 0.0958 / 0.5476`, `TCGA EHR p = 0.0037`, `BUSI` Salt & Pepper collapse to `0.4349`).
- **[DEFERRED TO FUTURE WORK / PROSPECTIVE STUDY]** External multi-center validation with true $k \ge 5$ paired cohorts, higher-resolution patch MIL for mammography (`CBIS`), and CUDA inference benchmarking on clinical GPU nodes.
