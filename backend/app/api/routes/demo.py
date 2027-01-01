"""Public Sample-Data / Demo endpoints completely isolated from persisted clinical records."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, Query
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response

from ...database.models import DiagnosticReport
from ...schemas import (
    DemoCasePayloadResponse,
    DemoCasesListResponse,
    DemoExplainabilityResponse,
    DemoPdfExportRequest,
    DemoReportResponse,
    DemoRunResponse,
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


def _render_demo_pdf_bytes(
    *,
    demo_case_id: str,
    demo_patient_id: str,
    task_type: str,
    result_summary: dict,
    prediction: str,
    predicted_label: int,
    confidence: float,
    uncertainty: float,
    triage_tier: str,
    agreement_pct: float,
    model_version: str,
    latency_ms: float,
    modalities_used: list[str],
    missing_modalities: list[str],
    created_at: Optional[str] = None,
) -> bytes:
    transient_report = DiagnosticReport(
        id=f"DEMO-{demo_case_id}",
        case_id=f"DEMO-CASE-{demo_patient_id}",
        user_id="DEMO-VISITOR",
        modalities_used=modalities_used,
        missing_modalities=missing_modalities,
        prediction=prediction,
        predicted_label=predicted_label,
        confidence=confidence,
        uncertainty=uncertainty,
        triage_tier=triage_tier,
        agreement_pct=agreement_pct,
        model_version=model_version,
        latency_ms=latency_ms,
        created_at=created_at or datetime.now(timezone.utc).isoformat(),
        result_summary=result_summary,
    )
    return generate_clinical_report_pdf(
        report=transient_report,
        patient_identifier=f"{demo_patient_id} [SYNTHETIC DEMO]",
        task_type=validate_task_type(task_type),
        case_status="demo-evaluation",
        is_demo=True,
    )


@router.get("/demo/cases", response_model=DemoCasesListResponse)
def list_demo_cases(
    search: Optional[str] = Query(None),
    task_type: Optional[str] = Query(None),
    difficulty: Optional[str] = Query(None),
    demo_service: DemoService = Depends(get_demo_service),
) -> DemoCasesListResponse:
    """List controlled synthetic demo patients and sample clinical cases."""
    return demo_service.list_demo_cases(search=search, task_type=task_type, difficulty=difficulty)


@router.get("/demo/cases/{demo_case_id}", response_model=DemoCasePayloadResponse)
def load_demo_case(
    demo_case_id: str,
    demo_service: DemoService = Depends(get_demo_service),
) -> DemoCasePayloadResponse:
    """Load modality inputs and synthetic patient metadata for a single demo case."""
    return demo_service.load_demo_case(demo_case_id)


@router.post("/demo/run/{demo_case_id}", response_model=DemoRunResponse)
async def run_demo_case(
    demo_case_id: str,
    demo_service: DemoService = Depends(get_demo_service),
) -> DemoRunResponse:
    """Execute live PyTorch inference directly on a curated sample clinical case."""
    return await run_in_threadpool(demo_service.run_demo_case, demo_case_id)


@router.get("/demo/report/{demo_case_id}", response_model=DemoReportResponse)
async def get_demo_report(
    demo_case_id: str,
    demo_service: DemoService = Depends(get_demo_service),
) -> DemoReportResponse:
    """Retrieve a transient clinical diagnostic report generated from live model inference."""
    return await run_in_threadpool(demo_service.get_demo_report, demo_case_id)


@router.get("/demo/report/{demo_case_id}/pdf")
async def download_demo_report_pdf_by_id(
    demo_case_id: str,
    demo_service: DemoService = Depends(get_demo_service),
) -> Response:
    """Render and download a 2-page demo PDF report directly by demo_case_id."""
    report_data = await run_in_threadpool(demo_service.get_demo_report, demo_case_id)
    summary = _build_privacy_safe_report_summary(report_data.result)
    pdf_bytes = await run_in_threadpool(
        _render_demo_pdf_bytes,
        demo_case_id=report_data.demo_case_id,
        demo_patient_id=report_data.demo_patient_id,
        task_type=report_data.task_type,
        result_summary=summary,
        prediction=report_data.prediction,
        predicted_label=report_data.predicted_label,
        confidence=report_data.confidence,
        uncertainty=report_data.uncertainty,
        triage_tier=report_data.triage_tier,
        agreement_pct=report_data.agreement_pct,
        model_version=report_data.model_version,
        latency_ms=report_data.latency_ms,
        modalities_used=report_data.modalities_used,
        missing_modalities=report_data.missing_modalities,
        created_at=report_data.created_at,
    )
    filename = f"MammoSense_Demo_Report_{report_data.demo_patient_id}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )


@router.get("/demo/explainability/{demo_case_id}", response_model=DemoExplainabilityResponse)
async def get_demo_explainability(
    demo_case_id: str,
    demo_service: DemoService = Depends(get_demo_service),
) -> DemoExplainabilityResponse:
    """Return full multi-level explainability (Attention, Grad-CAM, SHAP) for a demo case."""
    return await run_in_threadpool(demo_service.get_demo_explainability, demo_case_id)


@router.post("/demo/report/pdf")
def export_demo_report_pdf(payload: DemoPdfExportRequest) -> Response:
    """Render a 2-page PDF evaluation report clearly marked 'Synthetic Demo Data - Not For Clinical Use'."""
    res = payload.result
    used_mods = [m.modality_key for m in res.modality_breakdown if m.present]
    missing_mods = [m.modality_key for m in res.modality_breakdown if not m.present]
    summary = _build_privacy_safe_report_summary(res)

    pdf_bytes = _render_demo_pdf_bytes(
        demo_case_id=payload.demo_case_id,
        demo_patient_id=payload.demo_patient_id,
        task_type=payload.task_type,
        result_summary=summary,
        prediction=res.predicted_class,
        predicted_label=res.predicted_label,
        confidence=res.calibrated_probability,
        uncertainty=res.mc_std,
        triage_tier=res.triage_tier,
        agreement_pct=res.agreement_pct,
        model_version=res.model_version,
        latency_ms=res.inference_latency_ms,
        modalities_used=used_mods,
        missing_modalities=missing_mods,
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
