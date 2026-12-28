"""Protected clinical case management and diagnostic report history routes."""

from __future__ import annotations

import sqlite3
from collections import Counter
from datetime import datetime, timezone
from typing import Dict, List, Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response

from ...auth import require_roles
from ...core.exceptions import MammoSenseAPIError, PayloadValidationError, ResourceNotFoundError
from ...core.logging import get_logger
from ...database.models import (
    CaseRepository,
    DiagnosticReport,
    PatientRepository,
    ReportRepository,
    User,
)
from ...database.session import get_db
from ...schemas import (
    CaseDetailResponse,
    CaseSummaryResponse,
    CreateCaseRequest,
    DeleteCaseResponse,
    DiagnosticReportDetail,
    DiagnosticReportSummary,
    ExplainabilitySummaryResponse,
    PatientSummaryResponse,
    UpdateCaseRequest,
    WorkspaceSummaryResponse,
)
from ...services.pdf_service import generate_clinical_report_pdf
from ...utils.validators import validate_task_type

logger = get_logger("mammosense.cases")
router = APIRouter(tags=["Clinical Cases & Reports"])

_ALLOWED_MODALITY_KEYS = {
    "mammography",
    "ultrasound",
    "histopathology",
    "mri",
    "clinical",
    "ehr",
    "rna_cnv",
}
_ALLOWED_STATUSES = {"created", "analyzed", "reviewed", "archived"}


def _to_report_summary(
    r: DiagnosticReport,
    *,
    task_type: Optional[str] = None,
    case_status: Optional[str] = None,
    patient_id: Optional[str] = None,
    patient_identifier: Optional[str] = None,
) -> DiagnosticReportSummary:
    return DiagnosticReportSummary(
        id=r.id,
        case_id=r.case_id,
        user_id=r.user_id,
        modalities_used=r.modalities_used,
        missing_modalities=r.missing_modalities,
        prediction=r.prediction,
        predicted_label=r.predicted_label,
        confidence=r.confidence,
        uncertainty=r.uncertainty,
        triage_tier=r.triage_tier,
        agreement_pct=r.agreement_pct,
        model_version=r.model_version,
        latency_ms=r.latency_ms,
        created_at=r.created_at,
        task_type=task_type,
        case_status=case_status,
        patient_id=patient_id,
        patient_identifier=patient_identifier,
    )


def _assert_case_access(record_created_by: str, current_user: User) -> None:
    if record_created_by != current_user.id and current_user.role.lower() != "admin":
        raise MammoSenseAPIError(
            detail="You do not have permission to access this clinical case.",
            status_code=403,
            error_code="CASE_ACCESS_DENIED",
        )


def _clean_modalities(modalities: List[str]) -> List[str]:
    clean_mods = [m.strip().lower() for m in modalities if m.strip()]
    invalid_mods = [m for m in clean_mods if m not in _ALLOWED_MODALITY_KEYS]
    if invalid_mods:
        raise PayloadValidationError(
            f"Unsupported modality keys: {', '.join(invalid_mods)}.",
            status_code=422,
            error_code="INVALID_MODALITY_KEY",
        )
    return clean_mods


@router.post("/cases", response_model=CaseDetailResponse, status_code=201)
def create_case(
    payload: CreateCaseRequest,
    current_user: User = Depends(require_roles("doctor", "researcher", "admin")),
    db: sqlite3.Connection = Depends(get_db),
) -> CaseDetailResponse:
    """Create a real persisted patient case scoped to an existing patient_id or patient_identifier."""
    task_clean = validate_task_type(payload.task_type)
    clean_mods = _clean_modalities(payload.available_modalities)

    if payload.patient_id and payload.patient_id.strip():
        patient = PatientRepository.get_by_id(db, payload.patient_id.strip())
        if patient is None:
            raise ResourceNotFoundError(
                f"Patient {payload.patient_id!r} not found.",
                error_code="PATIENT_NOT_FOUND",
            )
        if patient.created_by != current_user.id and current_user.role.lower() != "admin":
            raise MammoSenseAPIError(
                detail="You do not have permission to create a case for this patient.",
                status_code=403,
                error_code="PATIENT_ACCESS_DENIED",
            )
    elif payload.patient_identifier and payload.patient_identifier.strip():
        ident = payload.patient_identifier.strip()
        if len(ident) < 2:
            raise PayloadValidationError("patient_identifier must be at least 2 characters.", status_code=422)
        patient = PatientRepository.get_or_create(
            db,
            patient_identifier=ident,
            created_by=current_user.id,
        )
    else:
        raise PayloadValidationError(
            "Either patient_id or patient_identifier is required to create a clinical case.",
            status_code=422,
            error_code="MISSING_PATIENT_REFERENCE",
        )

    case = CaseRepository.create(
        db,
        patient_id=patient.id,
        created_by=current_user.id,
        task_type=task_clean,
        available_modalities=clean_mods,
        notes=payload.notes,
        status="created",
    )
    logger.info("Created case_id=%s patient=%s by user_id=%s", case.id, patient.patient_identifier, current_user.id)
    return CaseDetailResponse(
        id=case.id,
        patient_id=case.patient_id,
        patient_identifier=patient.patient_identifier,
        created_by=case.created_by,
        available_modalities=case.available_modalities,
        task_type=case.task_type,
        status=case.status,
        notes=case.notes,
        created_at=case.created_at,
        reports=[],
    )


@router.get("/cases", response_model=List[CaseSummaryResponse])
def list_cases(
    search: Optional[str] = Query(None),
    status: Optional[str] = Query(None),
    task_type: Optional[str] = Query(None),
    patient_id: Optional[str] = Query(None),
    current_user: User = Depends(require_roles("doctor", "researcher", "admin")),
    db: sqlite3.Connection = Depends(get_db),
) -> List[CaseSummaryResponse]:
    """List persisted cases owned by the user (or all cases for Admin) with optional filters."""
    rows = CaseRepository.list_for_user(
        db,
        user_id=current_user.id,
        include_all=(current_user.role.lower() == "admin"),
        patient_id=patient_id,
        search=search,
        status=status,
        task_type=task_type,
    )
    return [
        CaseSummaryResponse(
            id=item["case"].id,
            patient_id=item["case"].patient_id,
            patient_identifier=item["patient_identifier"],
            created_by=item["case"].created_by,
            available_modalities=item["case"].available_modalities,
            task_type=item["case"].task_type,
            status=item["case"].status,
            notes=item["case"].notes,
            created_at=item["case"].created_at,
            report_count=item["report_count"],
            latest_report_id=item["latest_report_id"],
            latest_prediction=item["latest_prediction"],
            latest_confidence=item["latest_confidence"],
            latest_triage_tier=item["latest_triage_tier"],
        )
        for item in rows
    ]


@router.get("/cases/{case_id}", response_model=CaseDetailResponse)
def get_case_details(
    case_id: str,
    current_user: User = Depends(require_roles("doctor", "researcher", "admin")),
    db: sqlite3.Connection = Depends(get_db),
) -> CaseDetailResponse:
    """Retrieve stored metadata and diagnostic reports for a single case."""
    found = CaseRepository.get_by_id(db, case_id)
    if found is None:
        raise ResourceNotFoundError(f"Clinical case {case_id!r} not found.", error_code="CASE_NOT_FOUND")
    case = found["case"]
    _assert_case_access(case.created_by, current_user)
    reports = ReportRepository.list_for_case(db, case.id)
    return CaseDetailResponse(
        id=case.id,
        patient_id=case.patient_id,
        patient_identifier=found["patient_identifier"],
        created_by=case.created_by,
        available_modalities=case.available_modalities,
        task_type=case.task_type,
        status=case.status,
        notes=case.notes,
        created_at=case.created_at,
        reports=[
            _to_report_summary(
                r,
                task_type=case.task_type,
                case_status=case.status,
                patient_id=case.patient_id,
                patient_identifier=found["patient_identifier"],
            )
            for r in reports
        ],
    )


@router.patch("/cases/{case_id}", response_model=CaseDetailResponse)
def update_case(
    case_id: str,
    payload: UpdateCaseRequest,
    current_user: User = Depends(require_roles("doctor", "researcher", "admin")),
    db: sqlite3.Connection = Depends(get_db),
) -> CaseDetailResponse:
    """Update clinical case status, task_type, notes, or declared modalities."""
    found = CaseRepository.get_by_id(db, case_id)
    if found is None:
        raise ResourceNotFoundError(f"Clinical case {case_id!r} not found.", error_code="CASE_NOT_FOUND")
    existing_case = found["case"]
    _assert_case_access(existing_case.created_by, current_user)

    next_status: Optional[str] = None
    if payload.status is not None:
        s_clean = payload.status.strip().lower()
        if s_clean not in _ALLOWED_STATUSES:
            raise PayloadValidationError(f"Invalid status {payload.status!r}.", status_code=422)
        next_status = s_clean

    next_task = validate_task_type(payload.task_type) if payload.task_type is not None else None
    next_mods = _clean_modalities(payload.available_modalities) if payload.available_modalities is not None else None

    updated = CaseRepository.update(
        db,
        case_id=case_id,
        status=next_status,
        task_type=next_task,
        available_modalities=next_mods,
        notes=payload.notes,
    )
    if updated is None:
        raise ResourceNotFoundError(f"Clinical case {case_id!r} not found.", error_code="CASE_NOT_FOUND")
    case = updated["case"]
    reports = ReportRepository.list_for_case(db, case.id)
    return CaseDetailResponse(
        id=case.id,
        patient_id=case.patient_id,
        patient_identifier=updated["patient_identifier"],
        created_by=case.created_by,
        available_modalities=case.available_modalities,
        task_type=case.task_type,
        status=case.status,
        notes=case.notes,
        created_at=case.created_at,
        reports=[
            _to_report_summary(
                r,
                task_type=case.task_type,
                case_status=case.status,
                patient_id=case.patient_id,
                patient_identifier=updated["patient_identifier"],
            )
            for r in reports
        ],
    )


@router.delete("/cases/{case_id}", response_model=DeleteCaseResponse)
def delete_case(
    case_id: str,
    current_user: User = Depends(require_roles("doctor", "researcher", "admin")),
    db: sqlite3.Connection = Depends(get_db),
) -> DeleteCaseResponse:
    """Delete a persisted clinical case and cascade its diagnostic reports."""
    found = CaseRepository.get_by_id(db, case_id)
    if found is None:
        raise ResourceNotFoundError(f"Clinical case {case_id!r} not found.", error_code="CASE_NOT_FOUND")
    case = found["case"]
    _assert_case_access(case.created_by, current_user)
    deleted = CaseRepository.delete(db, case_id)
    logger.info("Deleted case_id=%s by user_id=%s", case_id, current_user.id)
    return DeleteCaseResponse(deleted=deleted, case_id=case_id)


@router.get("/reports", response_model=List[DiagnosticReportSummary])
def list_reports(
    search: Optional[str] = Query(None),
    task_type: Optional[str] = Query(None),
    triage_tier: Optional[str] = Query(None),
    current_user: User = Depends(require_roles("doctor", "researcher", "admin")),
    db: sqlite3.Connection = Depends(get_db),
) -> List[DiagnosticReportSummary]:
    """List persisted diagnostic reports generated from real PyTorch inference runs."""
    rows = ReportRepository.list_for_user(
        db,
        user_id=current_user.id,
        include_all=(current_user.role.lower() == "admin"),
        search=search,
        task_type=task_type,
        triage_tier=triage_tier,
    )
    return [
        _to_report_summary(
            item["report"],
            task_type=item["task_type"],
            case_status=item["case_status"],
            patient_id=item["patient_id"],
            patient_identifier=item["patient_identifier"],
        )
        for item in rows
    ]


@router.get("/reports/{report_id}", response_model=DiagnosticReportDetail)
def get_report_detail(
    report_id: str,
    current_user: User = Depends(require_roles("doctor", "researcher", "admin")),
    db: sqlite3.Connection = Depends(get_db),
) -> DiagnosticReportDetail:
    """Retrieve a persisted clinical report including structured XAI & risk details."""
    found = ReportRepository.get_by_id(db, report_id)
    if found is None:
        raise ResourceNotFoundError(f"Diagnostic report {report_id!r} not found.", error_code="REPORT_NOT_FOUND")
    rep: DiagnosticReport = found["report"]
    _assert_case_access(rep.user_id, current_user)
    return DiagnosticReportDetail(
        id=rep.id,
        case_id=rep.case_id,
        user_id=rep.user_id,
        modalities_used=rep.modalities_used,
        missing_modalities=rep.missing_modalities,
        prediction=rep.prediction,
        predicted_label=rep.predicted_label,
        confidence=rep.confidence,
        uncertainty=rep.uncertainty,
        triage_tier=rep.triage_tier,
        agreement_pct=rep.agreement_pct,
        model_version=rep.model_version,
        latency_ms=rep.latency_ms,
        created_at=rep.created_at,
        task_type=found["task_type"],
        case_status=found["case_status"],
        patient_id=found["patient_id"],
        patient_identifier=found["patient_identifier"],
        result_summary=rep.result_summary,
    )


@router.get("/explainability/{report_id}", response_model=ExplainabilitySummaryResponse)
def get_explainability_summary(
    report_id: str,
    current_user: User = Depends(require_roles("doctor", "researcher", "admin")),
    db: sqlite3.Connection = Depends(get_db),
) -> ExplainabilitySummaryResponse:
    """Return human-readable clinical reasoning, dominant modality, weights, and SHAP evidence."""
    found = ReportRepository.get_by_id(db, report_id)
    if found is None:
        raise ResourceNotFoundError(f"Diagnostic report {report_id!r} not found.", error_code="REPORT_NOT_FOUND")
    rep: DiagnosticReport = found["report"]
    _assert_case_access(rep.user_id, current_user)

    summary = rep.result_summary or {}
    breakdown = list(summary.get("modality_breakdown") or [])
    active_sorted = sorted(
        [b for b in breakdown if b.get("present")],
        key=lambda x: -float(x.get("influence_pct") or 0.0),
    )
    dominant = active_sorted[0] if active_sorted else None
    dom_name = str(dominant.get("display_name") or dominant.get("modality_key")) if dominant else None
    dom_pct = float(dominant.get("influence_pct") or 0.0) if dominant else None

    if dom_name and dom_pct is not None:
        missing_note = (
            f"{len(rep.missing_modalities)} unavailable modality input(s) were automatically masked to 0% weight."
            if rep.missing_modalities
            else "All 7 modality slots were accounted for."
        )
        human_explanation = (
            f"For patient {found['patient_identifier']}, MammoSense predicted {rep.prediction} "
            f"with {rep.confidence * 100:.1f}% calibrated confidence. The primary decision driver was "
            f"{dom_name} ({dom_pct:.1f}% gated attention influence). {missing_note}"
        )
    else:
        human_explanation = (
            f"For patient {found['patient_identifier']}, MammoSense predicted {rep.prediction} "
            f"across {len(rep.modalities_used)} active modality input(s)."
        )

    return ExplainabilitySummaryResponse(
        report_id=rep.id,
        case_id=rep.case_id,
        patient_identifier=found["patient_identifier"],
        task_type=found["task_type"],
        prediction=rep.prediction,
        confidence=rep.confidence,
        uncertainty=rep.uncertainty,
        agreement_pct=rep.agreement_pct,
        triage_tier=rep.triage_tier,
        model_version=rep.model_version,
        latency_ms=rep.latency_ms,
        created_at=rep.created_at,
        dominant_modality=dom_name,
        dominant_influence_pct=dom_pct,
        human_explanation=human_explanation,
        modalities_used=rep.modalities_used,
        missing_modalities=rep.missing_modalities,
        modality_breakdown=breakdown,
        tabular_attributions=list(summary.get("tabular_attributions") or []),
        visual_xai_modalities=list(summary.get("visual_xai_modalities") or []),
        result_summary=summary or None,
    )


@router.get("/reports/{report_id}/pdf")
def download_report_pdf(
    report_id: str,
    current_user: User = Depends(require_roles("doctor", "researcher", "admin")),
    db: sqlite3.Connection = Depends(get_db),
) -> Response:
    """Generate and download a real clinical PDF summary for a persisted report."""
    found = ReportRepository.get_by_id(db, report_id)
    if found is None:
        raise ResourceNotFoundError(f"Diagnostic report {report_id!r} not found.", error_code="REPORT_NOT_FOUND")
    rep: DiagnosticReport = found["report"]
    _assert_case_access(rep.user_id, current_user)

    pdf_bytes = generate_clinical_report_pdf(
        report=rep,
        patient_identifier=found["patient_identifier"],
        task_type=found["task_type"],
        case_status=found["case_status"],
    )
    filename = f"MammoSense_Report_{rep.id[:10]}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/workspace/summary", response_model=WorkspaceSummaryResponse)
def get_workspace_summary(
    current_user: User = Depends(require_roles("doctor", "researcher", "admin")),
    db: sqlite3.Connection = Depends(get_db),
) -> WorkspaceSummaryResponse:
    """Return live dashboard summary aggregated strictly from persisted SQLite rows."""
    include_all = current_user.role.lower() == "admin"
    today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    patient_rows = PatientRepository.list_for_user(db, user_id=current_user.id, include_all=include_all)
    case_rows = CaseRepository.list_for_user(db, user_id=current_user.id, include_all=include_all)
    report_rows = ReportRepository.list_for_user(db, user_id=current_user.id, include_all=include_all)

    triage_counts: Counter[str] = Counter()
    prediction_counts: Counter[str] = Counter()
    for item in report_rows:
        rep: DiagnosticReport = item["report"]
        triage_counts[rep.triage_tier] += 1
        prediction_counts[rep.prediction] += 1

    recent_patients = [
        PatientSummaryResponse(
            id=item["patient"].id,
            patient_identifier=item["patient"].patient_identifier,
            created_by=item["patient"].created_by,
            notes=item["patient"].notes,
            created_at=item["patient"].created_at,
            case_count=item["case_count"],
            latest_case_at=item["latest_case_at"],
        )
        for item in patient_rows[:5]
    ]
    recent_cases = [
        CaseSummaryResponse(
            id=item["case"].id,
            patient_id=item["case"].patient_id,
            patient_identifier=item["patient_identifier"],
            created_by=item["case"].created_by,
            available_modalities=item["case"].available_modalities,
            task_type=item["case"].task_type,
            status=item["case"].status,
            notes=item["case"].notes,
            created_at=item["case"].created_at,
            report_count=item["report_count"],
            latest_report_id=item["latest_report_id"],
            latest_prediction=item["latest_prediction"],
            latest_confidence=item["latest_confidence"],
            latest_triage_tier=item["latest_triage_tier"],
        )
        for item in case_rows[:5]
    ]
    recent_reports = [
        _to_report_summary(
            item["report"],
            task_type=item["task_type"],
            case_status=item["case_status"],
            patient_id=item["patient_id"],
            patient_identifier=item["patient_identifier"],
        )
        for item in report_rows[:5]
    ]

    db_status = "connected"
    try:
        db.execute("SELECT 1").fetchone()
    except Exception:
        db_status = "error"

    return WorkspaceSummaryResponse(
        today_utc=today_prefix,
        database_status=db_status,
        model_version="Unified7ModalityFusionNet (final_proposed_7mod.pt)",
        total_patients=len(patient_rows),
        total_cases=len(case_rows),
        analyzed_cases=sum(1 for i in case_rows if i["case"].status == "analyzed"),
        reviewed_cases=sum(1 for i in case_rows if i["case"].status == "reviewed"),
        total_reports=len(report_rows),
        today_patients=sum(1 for i in patient_rows if i["patient"].created_at.startswith(today_prefix)),
        today_cases=sum(1 for i in case_rows if i["case"].created_at.startswith(today_prefix)),
        today_reports=sum(1 for i in report_rows if i["report"].created_at.startswith(today_prefix)),
        triage_counts=dict(triage_counts),
        prediction_counts=dict(prediction_counts),
        recent_patients=recent_patients,
        recent_cases=recent_cases,
        recent_reports=recent_reports,
    )
