"""Typed catalog of 10 synthetic demonstration cases backed by real held-out test records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from ..schemas import DemoPatientSummary
from .sample_data import DEMO_SAFETY_LABEL


@dataclass(frozen=True)
class DemoSpec:
    """Immutable specification of one public sample clinical scenario."""

    demo_case_id: str
    patient_tag: str
    backing_preset_id: str
    title: str
    subtitle: str
    description: str
    task_type: str
    prediction_type: str
    difficulty: str
    clinical_summary: str
    expected_prediction_hint: str
    expected_confidence_hint: str
    patient: DemoPatientSummary
    available_modalities: Tuple[str, ...]
    expected_highlights: str
    research_capability: str


_DEMO_CATALOG: Tuple[DemoSpec, ...] = (
    DemoSpec(
        demo_case_id="demo_early_cancer",
        patient_tag="Patient A",
        backing_preset_id="screening_multimodal",
        title="Patient A — Early Breast Cancer Screening",
        subtitle="Mammography + Ultrasound + Clinical FNA Biomarkers",
        description=(
            "Simulates a positive outpatient triple-assessment screening case combining digital "
            "mammography, B-mode ultrasound, and 30 FNA cellular morphometry markers."
        ),
        task_type="diagnosis",
        prediction_type="Malignant Screening",
        difficulty="Routine",
        clinical_summary=(
            "Palpable irregular hypoechoic lesion accompanied by atypical FNA cytology nuclear features; "
            "MRI, EHR, and genomic panels are absent at initial screening."
        ),
        expected_prediction_hint="Malignant Screening Signal",
        expected_confidence_hint="Calibrated High Confidence",
        patient=DemoPatientSummary(
            demo_patient_id="DEMO-PAT-001",
            display_name="Patient A (Early Screening Malignancy)",
            age_years=49,
            gender="Female",
            clinical_profile="Suspicious palpable mass referred for triple-assessment diagnostic screening",
            clinical_notes="Dense breast tissue workup combining CBIS-DDSM, BUSI B-mode ultrasound, and FNA biomarkers.",
            synthetic_note="Synthetic persona mapped to held-out malignant CBIS-DDSM, BUSI & WBCD test inputs.",
            safety_label=DEMO_SAFETY_LABEL,
        ),
        available_modalities=("mammography", "ultrasound", "clinical"),
        expected_highlights="Dual-imaging Grad-CAM lesion localization + live WBCD permutation SHAP attributions.",
        research_capability="Track A Screening Fusion + Grad-CAM + Tabular SHAP",
    ),
    DemoSpec(
        demo_case_id="demo_benign_lesion",
        patient_tag="Patient B",
        backing_preset_id="screening_benign",
        title="Patient B — Benign Lesion Screening",
        subtitle="Mammography + Ultrasound + Benign FNA Biomarkers",
        description=(
            "Simulates a benign diagnostic workup using held-out negative CBIS-DDSM, BUSI benign "
            "ultrasound, and benign WBCD FNA measurements."
        ),
        task_type="diagnosis",
        prediction_type="Benign Screening",
        difficulty="Routine",
        clinical_summary=(
            "Well-circumscribed benign breast finding corroborated across mammography, ultrasound, "
            "and normal fine-needle aspirate cytomorphology."
        ),
        expected_prediction_hint="Benign / Low Risk",
        expected_confidence_hint="High Confidence (Tier 1)",
        patient=DemoPatientSummary(
            demo_patient_id="DEMO-PAT-002",
            display_name="Patient B (Benign Screening Lesion)",
            age_years=42,
            gender="Female",
            clinical_profile="Routine follow-up benign cystic lesion workup with negative FNA cytology",
            clinical_notes="Routine annual diagnostic screen confirming benign features and negative FNA nuclei.",
            synthetic_note="Synthetic persona mapped to held-out benign CBIS-DDSM, BUSI & WBCD test inputs.",
            safety_label=DEMO_SAFETY_LABEL,
        ),
        available_modalities=("mammography", "ultrasound", "clinical"),
        expected_highlights="Calibrated low-risk screening triage & protective SHAP negative risk shifts.",
        research_capability="False-Positive Suppression & Benign Calibration",
    ),
    DemoSpec(
        demo_case_id="demo_high_risk_complete",
        patient_tag="Patient C",
        backing_preset_id="tcga_complete",
        title="Patient C — High-Risk Invasive Staging (4-Modality Complete)",
        subtitle="Histopathology + Breast MRI + EHR + Genomic RNA_CNV",
        description=(
            "Complete 4-modality TCGA-BRCA staging consultation integrating whole-slide pathology, "
            "contrast MRI, EHR clinical record, and PCA-16 genomic copy-number/expression."
        ),
        task_type="t_stage",
        prediction_type="Complete 4-Modality Staging",
        difficulty="Comprehensive",
        clinical_summary=(
            "Full oncology workup with histopathology tile, DCE-MRI slice, structured EHR, "
            "and PCA-16 transcriptomic profile evaluating pathologic T-stage."
        ),
        expected_prediction_hint="T2+ Invasive High-Risk",
        expected_confidence_hint="High Multi-Exam Consensus",
        patient=DemoPatientSummary(
            demo_patient_id="DEMO-PAT-003",
            display_name="Patient C (Complete 4-Modality Staging)",
            age_years=58,
            gender="Female",
            clinical_profile="Invasive ductal carcinoma staging evaluation with complete paired records",
            clinical_notes="Multi-disciplinary tumor board baseline combining pathology, contrast MRI, EHR, and genomics.",
            synthetic_note="Synthetic persona mapped to held-out fold-4 paired TCGA-BRCA test patient.",
            safety_label=DEMO_SAFETY_LABEL,
        ),
        available_modalities=("histopathology", "mri", "ehr", "rna_cnv"),
        expected_highlights="High-confidence multi-exam adaptive gating across 4 active modalities.",
        research_capability="Track B 4-Modality Adaptive Gated Attention",
    ),
    DemoSpec(
        demo_case_id="demo_mri_missing",
        patient_tag="Patient D",
        backing_preset_id="tcga_complete",
        title="Patient D — Breast MRI Missing",
        subtitle="Histopathology + EHR + Genomic RNA_CNV (MRI Masked to 0%)",
        description=(
            "Evaluates diagnostic staging when contrast Breast MRI is unavailable due to claustrophobia, "
            "renal contraindication, or radiology scheduling backlog."
        ),
        task_type="t_stage",
        prediction_type="Missing-MRI Staging",
        difficulty="Intermediate",
        clinical_summary=(
            "Pre-operative workup lacking contrast MRI; MammoSense clamps the MRI gate logit to -inf "
            "and re-normalizes across pathology, EHR, and genomic tokens."
        ),
        expected_prediction_hint="Staging Preserved Without MRI",
        expected_confidence_hint="High Retention",
        patient=DemoPatientSummary(
            demo_patient_id="DEMO-PAT-004",
            display_name="Patient D (Breast MRI Unavailable)",
            age_years=61,
            gender="Female",
            clinical_profile="Pre-operative staging without contrast Breast MRI scan",
            clinical_notes="Contrast MRI contraindicated due to renal clearance threshold; relies on pathology + EHR + RNA.",
            synthetic_note="Synthetic ablation persona testing drop_mri resilience on real TCGA-BRCA inputs.",
            safety_label=DEMO_SAFETY_LABEL,
        ),
        available_modalities=("histopathology", "ehr", "rna_cnv"),
        expected_highlights="Masks MRI slot to 0.00% weight without imputation distortion or runtime crash.",
        research_capability="Exp 5 Single-Modality Drop (drop_mri)",
    ),
    DemoSpec(
        demo_case_id="demo_histopathology_missing",
        patient_tag="Patient E",
        backing_preset_id="tcga_complete",
        title="Patient E — Histopathology Slide Missing",
        subtitle="Breast MRI + EHR + Genomic RNA_CNV (H&E Masked to 0%)",
        description=(
            "Evaluates pre-biopsy or pending-pathology staging using Breast MRI, EHR, and genomic "
            "assay while digital histopathology tiles are absent."
        ),
        task_type="t_stage",
        prediction_type="Pending-Slide Staging",
        difficulty="Intermediate",
        clinical_summary=(
            "Staging assessment run before digital WSI scanning completes; retains 99.68% cross-validated "
            "ROC-AUC with zero attention assigned to the absent slide slot."
        ),
        expected_prediction_hint="99.68% AUC Retention",
        expected_confidence_hint="Consistent Consensus",
        patient=DemoPatientSummary(
            demo_patient_id="DEMO-PAT-005",
            display_name="Patient E (Histopathology Unavailable)",
            age_years=55,
            gender="Female",
            clinical_profile="Imaging & molecular staging while digitized H&E biopsy slide is pending",
            clinical_notes="Histopathology WSI slide still in staining queue; evaluated from MRI, EHR, and RNA_CNV.",
            synthetic_note="Synthetic ablation persona demonstrating 99.68% AUC retention under drop_histopathology.",
            safety_label=DEMO_SAFETY_LABEL,
        ),
        available_modalities=("mri", "ehr", "rna_cnv"),
        expected_highlights="Demonstrates 99.68% AUC retention when pathology tile slot is masked.",
        research_capability="Exp 5 Pathology Drop (99.68% AUC Retention)",
    ),
    DemoSpec(
        demo_case_id="demo_genomic_missing",
        patient_tag="Patient F",
        backing_preset_id="tcga_complete",
        title="Patient F — Genomic RNA_CNV Missing",
        subtitle="Histopathology + Breast MRI + EHR (Genomics Masked to 0%)",
        description=(
            "Simulates community hospital staging without costly multi-gene sequencing, relying strictly "
            "on Histopathology, Breast MRI, and standard EHR fields."
        ),
        task_type="t_stage",
        prediction_type="Non-Genomic Staging",
        difficulty="Intermediate",
        clinical_summary=(
            "Community oncology center assessment operating without molecular sequencing; avoids small-cohort "
            "genomic variance while raising retention to 117.24% in benchmark ablations."
        ),
        expected_prediction_hint="T2+ Invasive (No Genomics)",
        expected_confidence_hint="High Confidence (Tier 1)",
        patient=DemoPatientSummary(
            demo_patient_id="DEMO-PAT-006",
            display_name="Patient F (Genomic Panel Absent)",
            age_years=64,
            gender="Female",
            clinical_profile="Standard hospital imaging + EHR workup without RNA_CNV sequencing",
            clinical_notes="Genomic panel not ordered; standard pathology + MRI + clinical EHR workup.",
            synthetic_note="Synthetic ablation persona demonstrating 117.24% AUC retention under drop_rna_cnv.",
            safety_label=DEMO_SAFETY_LABEL,
        ),
        available_modalities=("histopathology", "mri", "ehr"),
        expected_highlights="Demonstrates improved AUC (117.24% retention) when noisy RNA_CNV is omitted.",
        research_capability="Exp 5 Genomic Drop (117.24% AUC Retention)",
    ),
    DemoSpec(
        demo_case_id="demo_multimodality_rescue",
        patient_tag="Patient G",
        backing_preset_id="tcga_missing",
        title="Patient G — Multi-Modality Incomplete Rescue (5 Masked)",
        subtitle="Histopathology + Genomic RNA_CNV Only (MRI & EHR Absent)",
        description=(
            "Stress-tests extreme missingness where both MRI and EHR are missing, forcing dynamic attention "
            "re-normalization and MC Dropout Tier 3 specialist escalation."
        ),
        task_type="t_stage",
        prediction_type="Uncertain Multi-Missing Rescue",
        difficulty="Challenging",
        clinical_summary=(
            "Borderline referral case with 5 of 7 modalities absent; demonstrates calibrated uncertainty "
            "awareness by triggering Tier 3 specialist deferral instead of an overconfident score."
        ),
        expected_prediction_hint="Borderline -> Tier 3 Deferral",
        expected_confidence_hint="Elevated Uncertainty (MC Triage)",
        patient=DemoPatientSummary(
            demo_patient_id="DEMO-PAT-007",
            display_name="Patient G (Multi-Modality Partial Rescue)",
            age_years=62,
            gender="Female",
            clinical_profile="Referral with partial pathology + molecular profile; MRI & EHR omitted",
            clinical_notes="External referral packet lacking radiology scans and EHR metadata; ideal flagship safety demo.",
            synthetic_note="Synthetic extreme-missingness persona triggering MC uncertainty escalation.",
            safety_label=DEMO_SAFETY_LABEL,
        ),
        available_modalities=("histopathology", "rna_cnv"),
        expected_highlights="Shows dynamic weight re-normalization plus Tier 3 uncertain case triage.",
        research_capability="Exp 6 Multi-Missing Rescue + MC Triage",
    ),
    DemoSpec(
        demo_case_id="demo_missing_clinical_ehr",
        patient_tag="Patient H",
        backing_preset_id="tcga_complete",
        title="Patient H — Missing Clinical & EHR Data",
        subtitle="Histopathology + Breast MRI + Genomic RNA_CNV (Tabular Records Absent)",
        description=(
            "Models an anonymized radiology-pathology molecular transfer where structured patient EHR "
            "history and FNA cytology measurements were stripped before consultation."
        ),
        task_type="t_stage",
        prediction_type="Imaging + Genomic Only",
        difficulty="Intermediate",
        clinical_summary=(
            "Zero tabular clinical/EHR availability (`drop_ehr`); isolates how visual imaging and genomic "
            "evidence re-balance attention without tabular leakage."
        ),
        expected_prediction_hint="98.21% AUC Retention",
        expected_confidence_hint="Calibrated Consensus",
        patient=DemoPatientSummary(
            demo_patient_id="DEMO-PAT-008",
            display_name="Patient H (Missing Clinical & EHR)",
            age_years=57,
            gender="Female",
            clinical_profile="De-identified pathology + MRI + RNA_CNV without structured EHR table",
            clinical_notes="Structured EHR transfer incomplete (`drop_ehr`); model retains 98.21% AUC on held-out OOF.",
            synthetic_note="Synthetic ablation persona verifying drop_ehr stability without tabular imputation.",
            safety_label=DEMO_SAFETY_LABEL,
        ),
        available_modalities=("histopathology", "mri", "rna_cnv"),
        expected_highlights="Maintains 98.21% AUC retention (`drop_ehr`) with zero tabular EHR weight leakage.",
        research_capability="Exp 5 EHR Drop Resilience (98.21% Retention)",
    ),
    DemoSpec(
        demo_case_id="demo_early_stage_ultrasound",
        patient_tag="Patient I",
        backing_preset_id="screening_benign",
        title="Patient I — Early Ultrasound & Cytology Triage (No Mammogram)",
        subtitle="Ultrasound + Clinical FNA Biomarkers Only",
        description=(
            "Represents a younger outpatient encounter utilizing targeted breast ultrasound and FNA "
            "cytology where ionizing mammography was deferred."
        ),
        task_type="diagnosis",
        prediction_type="Radiation-Free Screening",
        difficulty="Routine",
        clinical_summary=(
            "Outpatient screening pairing BUSI ultrasound Grad-CAM localization with WBCD cytology SHAP "
            "biomarkers while masking mammography, MRI, EHR, and genomics."
        ),
        expected_prediction_hint="Benign Targeted Triage",
        expected_confidence_hint="High Confidence",
        patient=DemoPatientSummary(
            demo_patient_id="DEMO-PAT-009",
            display_name="Patient I (Early Dual Screening)",
            age_years=34,
            gender="Female",
            clinical_profile="Young patient workup combining ultrasound + FNA cytology without mammography",
            clinical_notes="Radiation-sparing young-patient evaluation fusing ultrasound + 30 FNA measurements.",
            synthetic_note="Synthetic dual-modality screening persona backed by held-out BUSI & WBCD records.",
            safety_label=DEMO_SAFETY_LABEL,
        ),
        available_modalities=("ultrasound", "clinical"),
        expected_highlights="Demonstrates dual Ultrasound Grad-CAM + FNA SHAP without mammography input.",
        research_capability="Focused Dual Screening + SHAP Attribution",
    ),
    DemoSpec(
        demo_case_id="demo_mixed_unimodal_mri",
        patient_tag="Patient J",
        backing_preset_id="tcga_complete",
        title="Patient J — Single-Modality MRI Fallback (6 Masked)",
        subtitle="Breast MRI Only (All 6 Complementary Modalities Absent)",
        description=(
            "Tests minimum-viable 1-of-7 graceful fallback where only a single Breast MRI slice is "
            "present, matching Exp 6 unimodal mri_only stress testing."
        ),
        task_type="t_stage",
        prediction_type="Unimodal Fallback",
        difficulty="Stress Test",
        clinical_summary=(
            "Single-active-slot fallback (`mri_only`): 6 absent slots receive exact 0.00% attention "
            "and Breast MRI receives 100.0% gated weight with live Grad-CAM saliency."
        ),
        expected_prediction_hint="100% MRI Weight (Exp 6)",
        expected_confidence_hint="Unimodal Fallback",
        patient=DemoPatientSummary(
            demo_patient_id="DEMO-PAT-010",
            display_name="Patient J (Single-Modality MRI Only)",
            age_years=52,
            gender="Female",
            clinical_profile="Emergency standalone Breast MRI review before pathology/lab availability",
            clinical_notes="Extreme 6-of-7 missingness stress test verifying Exp 6 mri_only fallback stability.",
            synthetic_note="Synthetic unimodal fallback persona testing mri_only resilience (Exp 6).",
            safety_label=DEMO_SAFETY_LABEL,
        ),
        available_modalities=("mri",),
        expected_highlights="Assigns exact 100.0% weight to MRI + renders live MRI Grad-CAM/Grad-CAM++.",
        research_capability="Exp 6 Unimodal Fallback (mri_only) + Grad-CAM",
    ),
)

_CATALOG_BY_ID: Dict[str, DemoSpec] = {spec.demo_case_id: spec for spec in _DEMO_CATALOG}
_ALIASES: Dict[str, str] = {
    "demo_complete_workup": "demo_high_risk_complete",
    "demo_missing_modalities": "demo_multimodality_rescue",
    "demo_screening_trio": "demo_early_cancer",
    "demo_clinical_biomarkers_only": "demo_early_cancer",
}


def get_demo_catalog() -> Tuple[DemoSpec, ...]:
    """Return immutable catalog of curated synthetic demo specifications."""
    return _DEMO_CATALOG


def resolve_demo_spec(demo_case_id: str) -> DemoSpec | None:
    """Resolve a demo_case_id or legacy alias to its DemoSpec."""
    raw_key = demo_case_id.strip().lower()
    key = _ALIASES.get(raw_key, raw_key)
    return _CATALOG_BY_ID.get(key)
