"""Protected clinical case management and diagnostic report history routes."""

from __future__ import annotations

import sqlite3
from typing import List, Optional

from fastapi import APIRouter, Depends, Query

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
    UpdateCaseRequest,
)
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
    assert updated is not None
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
