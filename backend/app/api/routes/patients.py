"""Protected Patient Management endpoints scoped cleanly to authenticated users."""

from __future__ import annotations

import sqlite3
from typing import List, Optional

from fastapi import APIRouter, Depends, Query

from ...auth import require_roles
from ...core.exceptions import MammoSenseAPIError, PayloadValidationError, ResourceNotFoundError
from ...core.logging import get_logger
from ...database.models import CaseRepository, PatientRepository, User
from ...database.session import get_db
from ...schemas import (
    CaseSummaryResponse,
    CreatePatientRequest,
    DeletePatientResponse,
    PatientDetailResponse,
    PatientSummaryResponse,
)

logger = get_logger("mammosense.patients")
router = APIRouter(prefix="/patients", tags=["Patients"])


def _assert_patient_access(created_by: str, current_user: User) -> None:
    if created_by != current_user.id and current_user.role.lower() != "admin":
        raise MammoSenseAPIError(
            detail="You do not have permission to access this patient record.",
            status_code=403,
            error_code="PATIENT_ACCESS_DENIED",
        )


@router.post("", response_model=PatientSummaryResponse, status_code=201)
def create_patient(
    payload: CreatePatientRequest,
    current_user: User = Depends(require_roles("doctor", "researcher", "admin")),
    db: sqlite3.Connection = Depends(get_db),
) -> PatientSummaryResponse:
    """Create a unique patient record owned by the authenticated clinician/researcher."""
    ident = payload.patient_identifier.strip()
    if len(ident) < 2:
        raise PayloadValidationError(
            "patient_identifier must contain at least 2 non-whitespace characters.",
            status_code=422,
            error_code="INVALID_PATIENT_IDENTIFIER",
        )

    existing = PatientRepository.get_by_identifier(
        db,
        patient_identifier=ident,
        created_by=current_user.id,
    )
    if existing is not None:
        raise MammoSenseAPIError(
            detail=f"Patient identifier {ident!r} is already registered in your workspace.",
            status_code=409,
            error_code="DUPLICATE_PATIENT_IDENTIFIER",
        )

    patient = PatientRepository.create(
        db,
        patient_identifier=ident,
        created_by=current_user.id,
        notes=payload.notes,
    )
    logger.info("Created patient_id=%s ident=%s user_id=%s", patient.id, patient.patient_identifier, current_user.id)
    return PatientSummaryResponse(
        id=patient.id,
        patient_identifier=patient.patient_identifier,
        created_by=patient.created_by,
        notes=patient.notes,
        created_at=patient.created_at,
        case_count=0,
        latest_case_at=None,
    )


@router.get("", response_model=List[PatientSummaryResponse])
def list_patients(
    search: Optional[str] = Query(None, description="Optional case-insensitive identifier or notes filter."),
    current_user: User = Depends(require_roles("doctor", "researcher", "admin")),
    db: sqlite3.Connection = Depends(get_db),
) -> List[PatientSummaryResponse]:
    """List persisted patients owned by the user (or all for Admin)."""
    rows = PatientRepository.list_for_user(
        db,
        user_id=current_user.id,
        include_all=(current_user.role.lower() == "admin"),
        search=search,
    )
    return [
        PatientSummaryResponse(
            id=item["patient"].id,
            patient_identifier=item["patient"].patient_identifier,
            created_by=item["patient"].created_by,
            notes=item["patient"].notes,
            created_at=item["patient"].created_at,
            case_count=item["case_count"],
            latest_case_at=item["latest_case_at"],
        )
        for item in rows
    ]


@router.get("/{patient_id}", response_model=PatientDetailResponse)
def get_patient(
    patient_id: str,
    current_user: User = Depends(require_roles("doctor", "researcher", "admin")),
    db: sqlite3.Connection = Depends(get_db),
) -> PatientDetailResponse:
    """Retrieve a single patient along with all linked clinical cases."""
    patient = PatientRepository.get_by_id(db, patient_id)
    if patient is None:
        raise ResourceNotFoundError(f"Patient {patient_id!r} not found.", error_code="PATIENT_NOT_FOUND")
    _assert_patient_access(patient.created_by, current_user)

    case_rows = CaseRepository.list_for_user(
        db,
        user_id=current_user.id,
        include_all=(current_user.role.lower() == "admin"),
        patient_id=patient.id,
    )
    cases = [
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
        for item in case_rows
    ]
    return PatientDetailResponse(
        id=patient.id,
        patient_identifier=patient.patient_identifier,
        created_by=patient.created_by,
        notes=patient.notes,
        created_at=patient.created_at,
        cases=cases,
    )


@router.delete("/{patient_id}", response_model=DeletePatientResponse)
def delete_patient(
    patient_id: str,
    current_user: User = Depends(require_roles("doctor", "researcher", "admin")),
    db: sqlite3.Connection = Depends(get_db),
) -> DeletePatientResponse:
    """Delete a patient record and cascade all linked cases and diagnostic reports."""
    patient = PatientRepository.get_by_id(db, patient_id)
    if patient is None:
        raise ResourceNotFoundError(f"Patient {patient_id!r} not found.", error_code="PATIENT_NOT_FOUND")
    _assert_patient_access(patient.created_by, current_user)
    deleted = PatientRepository.delete(db, patient_id)
    logger.info("Deleted patient_id=%s by user_id=%s", patient_id, current_user.id)
    return DeletePatientResponse(deleted=deleted, patient_id=patient_id)
