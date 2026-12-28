"""Isolated Demo Service Layer for public 'Use Sample Data' walkthroughs.

Strictly separated from persisted database tables (users, patients, clinical_cases,
diagnostic_reports). Supplies synthetic demo patient personas paired with held-out
model-compatible modality payloads so the real PyTorch pipeline executes end-to-end
without fabricating predictions or touching user records.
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
    backing_preset_id: str
    title: str
    subtitle: str
    description: str
    task_type: str
    patient: DemoPatientSummary
    available_modalities: Tuple[str, ...]
    expected_highlights: str
    only_clinical_wbcd: bool = False


_DEMO_CATALOG: Tuple[_DemoSpec, ...] = (
    _DemoSpec(
        demo_case_id="demo_complete_workup",
        backing_preset_id="tcga_complete",
        title="Demo Case A — Complete 4-Modality Oncology Workup",
        subtitle="Histopathology + Breast MRI + EHR + Genomic RNA_CNV",
        description=(
            "Simulates a comprehensive staging consultation arriving with pathology imaging, "
            "dynamic contrast MRI, structured EHR summary, and TCGA RNA_CNV genomic profile."
        ),
        task_type="t_stage",
        patient=DemoPatientSummary(
            demo_patient_id="DEMO-PAT-001",
            display_name="Demo Patient A (Synthetic Complete Profile)",
            age_years=58,
            clinical_profile="Post-biopsy IDC invasive ductal staging evaluation with full multimodal chart",
            synthetic_note="Synthetic evaluation persona mapped to held-out non-identifiable test modalities.",
            safety_label=DEMO_SAFETY_LABEL,
        ),
        available_modalities=("histopathology", "mri", "ehr", "rna_cnv"),
        expected_highlights="Demonstrates high-confidence multi-exam fusion with 3 missing screening slots masked to 0%.",
    ),
    _DemoSpec(
        demo_case_id="demo_missing_modalities",
        backing_preset_id="tcga_missing",
        title="Demo Case B — Missing-Modality Resilience (MRI & EHR Absent)",
        subtitle="Histopathology + Genomic RNA_CNV Only",
        description=(
            "Simulates a real-world clinic visit where contrast Breast MRI and EHR forms are delayed. "
            "Verifies zero-crash execution, 0.00% attention gating on missing exams, and MC uncertainty escalation."
        ),
        task_type="t_stage",
        patient=DemoPatientSummary(
            demo_patient_id="DEMO-PAT-002",
            display_name="Demo Patient B (Synthetic Incomplete Workup)",
            age_years=62,
            clinical_profile="Staging workup where radiology MRI & EHR chart could not be uploaded in time",
            synthetic_note="Synthetic evaluation persona designed to demonstrate Objective 2 missing-modality gating.",
            safety_label=DEMO_SAFETY_LABEL,
        ),
        available_modalities=("histopathology", "rna_cnv"),
        expected_highlights="Proves missing MRI/EHR receive exact 0.00% weight while dynamic gate re-normalizes across active slots.",
    ),
    _DemoSpec(
        demo_case_id="demo_screening_trio",
        backing_preset_id="screening_multimodal",
        title="Demo Case C — Diagnostic Screening Trio",
        subtitle="Mammography + Ultrasound + Clinical FNA Biomarkers",
        description=(
            "Simulates an ambulatory breast clinic combining digital mammography, B-mode ultrasound, "
            "and 30 fine-needle aspiration morphological measurements for malignancy screening."
        ),
        task_type="diagnosis",
        patient=DemoPatientSummary(
            demo_patient_id="DEMO-PAT-003",
            display_name="Demo Patient C (Synthetic Screening Trio)",
            age_years=49,
            clinical_profile="Outpatient suspicious palpable mass referred for triple-assessment diagnostic screening",
            synthetic_note="Synthetic evaluation persona pairing screening imaging with FNA cytomorphology.",
            safety_label=DEMO_SAFETY_LABEL,
        ),
        available_modalities=("mammography", "ultrasound", "clinical"),
        expected_highlights="Showcases dual-imaging Grad-CAM heatmaps plus live WBCD permutation SHAP clinical feature attributions.",
    ),
    _DemoSpec(
        demo_case_id="demo_clinical_biomarkers_only",
        backing_preset_id="screening_multimodal",
        title="Demo Case D — Tabular FNA Biomarkers Only (6 Modalities Missing)",
        subtitle="Clinical WBCD-30 Only (Zero Imaging Scans)",
        description=(
            "Demonstrates extreme single-modality graceful fallback when a rural clinic submits only "
            "30 cellular morphology measurements from fine-needle aspiration without radiology scans."
        ),
        task_type="diagnosis",
        patient=DemoPatientSummary(
            demo_patient_id="DEMO-PAT-004",
            display_name="Demo Patient D (Synthetic Rural Clinic FNA-Only)",
            age_years=53,
            clinical_profile="Single-modality tabular cytopathology assessment with zero imaging files",
            synthetic_note="Synthetic evaluation persona testing single-active-modality gated attention fallback.",
            safety_label=DEMO_SAFETY_LABEL,
        ),
        available_modalities=("clinical",),
        expected_highlights="Demonstrates 100% weight allocation to Clinical Biomarkers and live permutation SHAP drivers.",
        only_clinical_wbcd=True,
    ),
)

_CATALOG_BY_ID: Dict[str, _DemoSpec] = {spec.demo_case_id: spec for spec in _DEMO_CATALOG}


class DemoService:
    """Provides controlled synthetic demo patients & cases without touching SQLite."""

    def __init__(self, inference_service: CDSSInferenceService) -> None:
        self._inference_service = inference_service

    def list_demo_cases(self) -> DemoCasesListResponse:
        """Return catalog of synthetic demo patients and clinical cases."""
        items: List[DemoCaseListItem] = []
        for spec in _DEMO_CATALOG:
            missing = [m for m in ALL_MODALITY_KEYS if m not in spec.available_modalities]
            items.append(
                DemoCaseListItem(
                    demo_case_id=spec.demo_case_id,
                    title=spec.title,
                    subtitle=spec.subtitle,
                    description=spec.description,
                    task_type=spec.task_type,
                    patient=spec.patient,
                    available_modalities=list(spec.available_modalities),
                    missing_modalities=missing,
                    expected_highlights=spec.expected_highlights,
                    safety_label=DEMO_SAFETY_LABEL,
                )
            )
        return DemoCasesListResponse(
            safety_banner=DEMO_SAFETY_LABEL,
            total_cases=len(items),
            cases=items,
        )

    def load_demo_case(self, demo_case_id: str) -> DemoCasePayloadResponse:
        """Load synthetic metadata alongside real model-compatible modality inputs."""
        key = demo_case_id.strip().lower()
        spec = _CATALOG_BY_ID.get(key)
        if spec is None:
            raise ResourceNotFoundError(
                f"Unknown demo_case_id: {demo_case_id!r}",
                error_code="DEMO_CASE_NOT_FOUND",
            )
        preset = self._inference_service.get_real_preset(spec.backing_preset_id)
        missing = [m for m in ALL_MODALITY_KEYS if m not in spec.available_modalities]

        if spec.only_clinical_wbcd:
            images = []
            clinical_data = preset.clinical_data
            ehr_data = None
            rna_cnv_data = None
        else:
            images = preset.images
            clinical_data = preset.clinical_data
            ehr_data = preset.ehr_data
            rna_cnv_data = preset.rna_cnv_data

        return DemoCasePayloadResponse(
            demo_case_id=spec.demo_case_id,
            title=spec.title,
            subtitle=spec.subtitle,
            description=spec.description,
            task_type=spec.task_type,
            ground_truth_label=f"Evaluation Benchmark Reference: {preset.ground_truth_label}",
            patient=spec.patient,
            available_modalities=list(spec.available_modalities),
            missing_modalities=missing,
            images=images,
            clinical_data=clinical_data,
            ehr_data=ehr_data,
            rna_cnv_data=rna_cnv_data,
            safety_label=DEMO_SAFETY_LABEL,
            is_synthetic_demo=True,
        )
