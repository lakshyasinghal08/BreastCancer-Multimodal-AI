"""Public Sample-Data / Demo endpoints completely isolated from persisted clinical records."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends
from fastapi.responses import Response

from ...database.models import DiagnosticReport
from ...schemas import (
    DemoCasePayloadResponse,
    DemoCasesListResponse,
    DemoPdfExportRequest,
)
from ...services.demo_service import DemoService
from ...services.inference_service import CDSSInferenceService
from ...services.pdf_service import generate_clinical_report_pdf
from ...utils.validators import validate_task_type
from ..deps import get_cdss_service
from .inference import _build_privacy_safe_report_summary

router = APIRouter(tags=["Demo Showcase"])


def get_demo_service(service: CDSSInferenceService = Depends(get_cdss_service)) -> DemoService:
    return DemoService(service)


@router.get("/demo/cases", response_model=DemoCasesListResponse)
def list_demo_cases(demo_service: DemoService = Depends(get_demo_service)) -> DemoCasesListResponse:
    """List controlled synthetic demo patients and sample clinical cases."""
    return demo_service.list_demo_cases()


@router.get("/demo/cases/{demo_case_id}", response_model=DemoCasePayloadResponse)
def load_demo_case(
    demo_case_id: str,
    demo_service: DemoService = Depends(get_demo_service),
) -> DemoCasePayloadResponse:
    """Load modality inputs and synthetic patient metadata for a single demo case."""
    return demo_service.load_demo_case(demo_case_id)


@router.post("/demo/report/pdf")
def export_demo_report_pdf(payload: DemoPdfExportRequest) -> Response:
    """Render a 2-page PDF evaluation report clearly marked 'Synthetic Demo Data - Not For Clinical Use'."""
    res = payload.result
    task_clean = validate_task_type(payload.task_type)
    used_mods = [m.modality_key for m in res.modality_breakdown if m.present]
    missing_mods = [m.modality_key for m in res.modality_breakdown if not m.present]
    summary = _build_privacy_safe_report_summary(res)

    transient_report = DiagnosticReport(
        id=f"DEMO-{payload.demo_case_id}",
        case_id=f"DEMO-CASE-{payload.demo_patient_id}",
        user_id="DEMO-VISITOR",
        modalities_used=used_mods,
        missing_modalities=missing_mods,
        prediction=res.predicted_class,
        predicted_label=res.predicted_label,
        confidence=res.calibrated_probability,
        uncertainty=res.mc_std,
        triage_tier=res.triage_tier,
        agreement_pct=res.agreement_pct,
        model_version=res.model_version,
        latency_ms=res.inference_latency_ms,
        created_at=datetime.now(timezone.utc).isoformat(),
        result_summary=summary,
    )
    pdf_bytes = generate_clinical_report_pdf(
        report=transient_report,
        patient_identifier=f"{payload.demo_patient_id} [SYNTHETIC DEMO]",
        task_type=task_clean,
        case_status="demo-evaluation",
        is_demo=True,
    )
    filename = f"MammoSense_Demo_Report_{payload.demo_patient_id}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )
