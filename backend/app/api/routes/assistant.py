"""Protected & Demo AI Clinical Assistant REST endpoints (reasoning & grounded Q&A)."""

from __future__ import annotations

import sqlite3

from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool

from ...auth import require_roles
from ...core.exceptions import MammoSenseAPIError, ResourceNotFoundError
from ...database.models import DiagnosticReport, ReportRepository, User
from ...database.session import get_db
from ...schemas.assistant import (
    AssistantChatRequest,
    AssistantChatResponse,
    ClinicalAssistantReportResponse,
)
from ...services.clinical_assistant_service import (
    ClinicalAssistantService,
    GroundedCaseContext,
)
from ...services.demo_service import DemoService
from ...services.inference_service import CDSSInferenceService
from ..deps import get_cdss_service

router = APIRouter(tags=["AI Clinical Assistant"])


def _get_demo_service(service: CDSSInferenceService = Depends(get_cdss_service)) -> DemoService:
    return DemoService(service)


def _assert_report_owner(owner_user_id: str, current_user: User) -> None:
    if current_user.role.lower() != "admin" and owner_user_id != current_user.id:
        raise MammoSenseAPIError(
            detail="You do not have permission to access this diagnostic report's clinical assistant.",
            status_code=403,
            error_code="REPORT_ACCESS_DENIED",
        )


def _context_from_persisted_report(found: dict) -> GroundedCaseContext:
    rep: DiagnosticReport = found["report"]
    summary = rep.result_summary or {}
    return GroundedCaseContext(
        report_id=rep.id,
        case_id=rep.case_id,
        patient_identifier=str(found["patient_identifier"]),
        task_type=str(found["task_type"]),
        prediction=rep.prediction,
        predicted_label=rep.predicted_label,
        confidence=rep.confidence,
        uncertainty=rep.uncertainty,
        agreement_pct=rep.agreement_pct,
        triage_tier=rep.triage_tier,
        triage_code=str(summary.get("triage_code") or "tier-2"),
        triage_action_headline=str(summary.get("triage_action_headline") or rep.triage_tier),
        triage_risk_band=str(summary.get("triage_risk_band") or rep.prediction),
        triage_rationale=str(
            summary.get("triage_rationale")
            or f"Calibrated likelihood {rep.confidence * 100:.1f}% with MC std σ = {rep.uncertainty:.3f}."
        ),
        recommended_next_step=str(
            summary.get("recommended_next_step")
            or "Correlate AI findings with imaging and clinical history before diagnostic sign-off."
        ),
        model_version=rep.model_version,
        latency_ms=rep.latency_ms,
        created_at=rep.created_at,
        modalities_used=list(rep.modalities_used),
        missing_modalities=list(rep.missing_modalities),
        modality_breakdown=list(summary.get("modality_breakdown") or []),
        tabular_attributions=list(summary.get("tabular_attributions") or []),
        visual_xai_modalities=list(summary.get("visual_xai_modalities") or []),
        is_demo=False,
    )


def _context_from_demo(demo_report: Any) -> GroundedCaseContext:
    res = demo_report.result
    return GroundedCaseContext(
        report_id=demo_report.report_id,
        case_id=f"DEMO-{demo_report.demo_case_id}",
        patient_identifier=demo_report.demo_patient_id,
        task_type=demo_report.task_type,
        prediction=res.predicted_class,
        predicted_label=res.predicted_label,
        confidence=res.calibrated_probability,
        uncertainty=res.mc_std,
        agreement_pct=res.agreement_pct,
        triage_tier=res.triage_tier,
        triage_code=res.triage_code,
        triage_action_headline=res.triage_action_headline,
        triage_risk_band=res.triage_risk_band,
        triage_rationale=res.triage_rationale,
        recommended_next_step=res.recommended_next_step,
        model_version=res.model_version,
        latency_ms=res.inference_latency_ms,
        created_at=demo_report.created_at,
        modalities_used=list(demo_report.modalities_used),
        missing_modalities=list(demo_report.missing_modalities),
        modality_breakdown=[m.model_dump() for m in res.modality_breakdown],
        tabular_attributions=[tb.model_dump() for tb in res.tabular_attributions],
        visual_xai_modalities=[
            {
                "modality_key": g.modality_key,
                "display_name": g.display_name,
                "predicted_modality_prob": g.predicted_modality_prob,
                "target_class_index": g.target_class_index,
            }
            for g in res.gradcam_overlays
        ],
        patient_notes=demo_report.patient.clinical_notes or demo_report.clinical_summary,
        is_demo=True,
    )


@router.get("/assistant/report/{report_id}", response_model=ClinicalAssistantReportResponse)
def get_assistant_report(
    report_id: str,
    current_user: User = Depends(require_roles("doctor", "researcher", "admin")),
    db: sqlite3.Connection = Depends(get_db),
) -> ClinicalAssistantReportResponse:
    """Return structured AI Clinical Reasoning, evidence summary, reliability & recommendations."""
    found = ReportRepository.get_by_id(db, report_id)
    if found is None:
        raise ResourceNotFoundError(f"Diagnostic report {report_id!r} not found.", error_code="REPORT_NOT_FOUND")
    _assert_report_owner(found["report"].user_id, current_user)
    ctx = _context_from_persisted_report(found)
    return ClinicalAssistantService.build_report(ctx)


@router.post("/assistant/chat/{report_id}", response_model=AssistantChatResponse)
def chat_assistant_report(
    report_id: str,
    payload: AssistantChatRequest,
    current_user: User = Depends(require_roles("doctor", "researcher", "admin")),
    db: sqlite3.Connection = Depends(get_db),
) -> AssistantChatResponse:
    """Answer clinician questions grounded strictly in a persisted report's XAI & uncertainty context."""
    found = ReportRepository.get_by_id(db, report_id)
    if found is None:
        raise ResourceNotFoundError(f"Diagnostic report {report_id!r} not found.", error_code="REPORT_NOT_FOUND")
    _assert_report_owner(found["report"].user_id, current_user)
    ctx = _context_from_persisted_report(found)
    return ClinicalAssistantService.answer_question(ctx, payload.question)


@router.get("/assistant/demo/{demo_case_id}", response_model=ClinicalAssistantReportResponse)
async def get_demo_assistant_report(
    demo_case_id: str,
    demo_service: DemoService = Depends(_get_demo_service),
) -> ClinicalAssistantReportResponse:
    """Public read-only AI Clinical Assistant reasoning for curated demo cases (zero DB writes)."""
    demo_rep = await run_in_threadpool(demo_service.get_demo_report, demo_case_id)
    ctx = _context_from_demo(demo_rep)
    return ClinicalAssistantService.build_report(ctx)


@router.post("/assistant/demo/chat/{demo_case_id}", response_model=AssistantChatResponse)
async def chat_demo_assistant_report(
    demo_case_id: str,
    payload: AssistantChatRequest,
    demo_service: DemoService = Depends(_get_demo_service),
) -> AssistantChatResponse:
    """Public read-only grounded Q&A for curated demo cases (zero DB writes)."""
    demo_rep = await run_in_threadpool(demo_service.get_demo_report, demo_case_id)
    ctx = _context_from_demo(demo_rep)
    return ClinicalAssistantService.answer_question(ctx, payload.question)
