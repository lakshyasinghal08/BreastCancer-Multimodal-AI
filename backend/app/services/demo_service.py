"""Isolated Demo Service Layer for public 'Use Sample Case' walkthroughs.

Strictly separated from persisted database tables (users, patients, clinical_cases,
diagnostic_reports). Pairs 7 synthetic demo patient personas (Patients A-G) with real
held-out test modalities so the live PyTorch pipeline executes end-to-end with zero
fabricated predictions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from ..core.exceptions import ResourceNotFoundError
from ..schemas import (
    DemoCaseListItem,
    DemoCasePayloadResponse,
    DemoCasesListResponse,
    DemoPatientSummary,
)
from .inference_service import CDSSInferenceService

DEMO_SAFETY_LABEL = "Synthetic Demo Data - Not For Clinical Use"
ALL_MODALITY_KEYS: Tuple[str, ...] = (
    "mammography",
    "ultrasound",
    "histopathology",
    "mri",
    "clinical",
    "ehr",
    "rna_cnv",
)


@dataclass(frozen=True)
class _DemoSpec:
    demo_case_id: str
    patient_tag: str
    backing_preset_id: str
    title: str
    subtitle: str
    description: str
    task_type: str
    patient: DemoPatientSummary
    available_modalities: Tuple[str, ...]
    expected_highlights: str
    research_capability: str


_DEMO_CATALOG: Tuple[_DemoSpec, ...] = (
    _DemoSpec(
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
        patient=DemoPatientSummary(
            demo_patient_id="DEMO-PAT-001",
            display_name="Patient A (Early Screening Malignancy)",
            age_years=49,
            clinical_profile="Suspicious palpable mass referred for triple-assessment diagnostic screening",
            synthetic_note="Synthetic persona mapped to held-out malignant CBIS-DDSM, BUSI & WBCD test inputs.",
            safety_label=DEMO_SAFETY_LABEL,
        ),
        available_modalities=("mammography", "ultrasound", "clinical"),
        expected_highlights="Dual-imaging Grad-CAM lesion localization + live WBCD permutation SHAP attributions.",
        research_capability="Track A Screening Fusion + Grad-CAM + Tabular SHAP",
    ),
    _DemoSpec(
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
        patient=DemoPatientSummary(
            demo_patient_id="DEMO-PAT-002",
            display_name="Patient B (Benign Screening Lesion)",
            age_years=42,
            clinical_profile="Routine follow-up benign cystic lesion workup with negative FNA cytology",
            synthetic_note="Synthetic persona mapped to held-out benign CBIS-DDSM, BUSI & WBCD test inputs.",
            safety_label=DEMO_SAFETY_LABEL,
        ),
        available_modalities=("mammography", "ultrasound", "clinical"),
        expected_highlights="Calibrated low-risk screening triage & protective SHAP negative risk shifts.",
        research_capability="False-Positive Suppression & Benign Calibration",
    ),
    _DemoSpec(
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
        patient=DemoPatientSummary(
            demo_patient_id="DEMO-PAT-003",
            display_name="Patient C (Complete 4-Modality Staging)",
            age_years=58,
            clinical_profile="Invasive ductal carcinoma staging evaluation with complete paired records",
            synthetic_note="Synthetic persona mapped to held-out fold-4 paired TCGA-BRCA test patient.",
            safety_label=DEMO_SAFETY_LABEL,
        ),
        available_modalities=("histopathology", "mri", "ehr", "rna_cnv"),
        expected_highlights="High-confidence multi-exam adaptive gating across 4 active modalities.",
        research_capability="Track B 4-Modality Adaptive Gated Attention",
    ),
    _DemoSpec(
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
        patient=DemoPatientSummary(
            demo_patient_id="DEMO-PAT-004",
            display_name="Patient D (Breast MRI Unavailable)",
            age_years=61,
            clinical_profile="Pre-operative staging without contrast Breast MRI scan",
            synthetic_note="Synthetic ablation persona testing drop_mri resilience on real TCGA-BRCA inputs.",
            safety_label=DEMO_SAFETY_LABEL,
        ),
        available_modalities=("histopathology", "ehr", "rna_cnv"),
        expected_highlights="Masks MRI slot to 0.00% weight without imputation distortion or runtime crash.",
        research_capability="Exp 5 Single-Modality Drop (drop_mri)",
    ),
    _DemoSpec(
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
        patient=DemoPatientSummary(
            demo_patient_id="DEMO-PAT-005",
            display_name="Patient E (Histopathology Unavailable)",
            age_years=55,
            clinical_profile="Imaging & molecular staging while digitized H&E biopsy slide is pending",
            synthetic_note="Synthetic ablation persona demonstrating 99.68% AUC retention under drop_histopathology.",
            safety_label=DEMO_SAFETY_LABEL,
        ),
        available_modalities=("mri", "ehr", "rna_cnv"),
        expected_highlights="Demonstrates 99.68% AUC retention when pathology tile slot is masked.",
        research_capability="Exp 5 Pathology Drop (99.68% AUC Retention)",
    ),
    _DemoSpec(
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
        patient=DemoPatientSummary(
            demo_patient_id="DEMO-PAT-006",
            display_name="Patient F (Genomic Panel Absent)",
            age_years=64,
            clinical_profile="Standard hospital imaging + EHR workup without RNA_CNV sequencing",
            synthetic_note="Synthetic ablation persona demonstrating 117.24% AUC retention under drop_rna_cnv.",
            safety_label=DEMO_SAFETY_LABEL,
        ),
        available_modalities=("histopathology", "mri", "ehr"),
        expected_highlights="Demonstrates improved AUC (117.24% retention) when noisy RNA_CNV is omitted.",
        research_capability="Exp 5 Genomic Drop (117.24% AUC Retention)",
    ),
    _DemoSpec(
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
        patient=DemoPatientSummary(
            demo_patient_id="DEMO-PAT-007",
            display_name="Patient G (Multi-Modality Partial Rescue)",
            age_years=62,
            clinical_profile="Referral with partial pathology + molecular profile; MRI & EHR omitted",
            synthetic_note="Synthetic extreme-missingness persona triggering MC uncertainty escalation.",
            safety_label=DEMO_SAFETY_LABEL,
        ),
        available_modalities=("histopathology", "rna_cnv"),
        expected_highlights="Shows dynamic weight re-normalization plus Tier 3 uncertain case triage.",
        research_capability="Exp 6 Multi-Missing Rescue + MC Triage",
    ),
)

_CATALOG_BY_ID: Dict[str, _DemoSpec] = {spec.demo_case_id: spec for spec in _DEMO_CATALOG}
# Backward-compatible aliases for earlier Phase 6 IDs
_ALIASES: Dict[str, str] = {
    "demo_complete_workup": "demo_high_risk_complete",
    "demo_missing_modalities": "demo_multimodality_rescue",
    "demo_screening_trio": "demo_early_cancer",
    "demo_clinical_biomarkers_only": "demo_early_cancer",
}


class DemoService:
    """Provides 7 controlled synthetic demo patients paired with real model-ready modalities."""

    def __init__(self, inference_service: CDSSInferenceService) -> None:
        self._inference_service = inference_service

    def list_demo_cases(self) -> DemoCasesListResponse:
        """Return full 7-patient Sample Dataset Library catalog."""
        items: List[DemoCaseListItem] = []
        for spec in _DEMO_CATALOG:
            missing = [m for m in ALL_MODALITY_KEYS if m not in spec.available_modalities]
            items.append(
                DemoCaseListItem(
                    demo_case_id=spec.demo_case_id,
                    patient_tag=spec.patient_tag,
                    title=spec.title,
                    subtitle=spec.subtitle,
                    description=spec.description,
                    task_type=spec.task_type,
                    patient=spec.patient,
                    available_modalities=list(spec.available_modalities),
                    missing_modalities=missing,
                    expected_highlights=spec.expected_highlights,
                    research_capability=spec.research_capability,
                    safety_label=DEMO_SAFETY_LABEL,
                )
            )
        return DemoCasesListResponse(
            safety_banner=DEMO_SAFETY_LABEL,
            total_cases=len(items),
            cases=items,
        )

    def load_demo_case(self, demo_case_id: str) -> DemoCasePayloadResponse:
        """Load synthetic metadata alongside exact available modalities for live PyTorch inference."""
        raw_key = demo_case_id.strip().lower()
        key = _ALIASES.get(raw_key, raw_key)
        spec = _CATALOG_BY_ID.get(key)
        if spec is None:
            raise ResourceNotFoundError(
                f"Unknown demo_case_id: {demo_case_id!r}",
                error_code="DEMO_CASE_NOT_FOUND",
            )
        preset = self._inference_service.get_real_preset(spec.backing_preset_id)
        avail_set = set(spec.available_modalities)
        missing = [m for m in ALL_MODALITY_KEYS if m not in avail_set]

        images = [im for im in preset.images if im.modality_key in avail_set]
        clinical_data = preset.clinical_data if "clinical" in avail_set else None
        ehr_data = preset.ehr_data if "ehr" in avail_set else None
        rna_cnv_data = preset.rna_cnv_data if "rna_cnv" in avail_set else None

        return DemoCasePayloadResponse(
            demo_case_id=spec.demo_case_id,
            patient_tag=spec.patient_tag,
            title=spec.title,
            subtitle=spec.subtitle,
            description=spec.description,
            task_type=spec.task_type,
            ground_truth_label=f"Evaluation Reference: {preset.ground_truth_label}",
            patient=spec.patient,
            available_modalities=list(spec.available_modalities),
            missing_modalities=missing,
            research_capability=spec.research_capability,
            images=images,
            clinical_data=clinical_data,
            ehr_data=ehr_data,
            rna_cnv_data=rna_cnv_data,
            safety_label=DEMO_SAFETY_LABEL,
            is_synthetic_demo=True,
        )
