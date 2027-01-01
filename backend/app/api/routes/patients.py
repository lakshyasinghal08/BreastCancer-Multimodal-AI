"""Protected Patient Management endpoints scoped cleanly to authenticated users."""

from __future__ import annotations

import sqlite3
from typing import List, Optional

from fastapi import APIRouter, Depends, Query, Request

from ...auth import get_current_user
from ...core.exceptions import MammoSenseAPIError, PayloadValidationError, ResourceNotFoundError
from ...core.logging import get_logger
from ...database.models import CaseRepository, Patient, PatientRepository, User
from ...database.session import get_db
from ...schemas import (
    CaseSummaryResponse,
    CreatePatientRequest,
    DeletePatientResponse,
    PatientDetailResponse,
    PatientSummaryResponse,
)
from ...services.audit_service import AuditService
from ...services.organization_service import OrganizationService
from ...services.permission_service import PermissionService

logger = get_logger("mammosense.patients")
router = APIRouter(prefix="/patients", tags=["Patients"])


def _client_ip(request: Optional[Request]) -> str:
    if request is None:
        return "unknown"
    return request.headers.get("x-forwarded-for", "").split(",")[0].strip() or (
        request.client.host if request.client else "unknown"
    )


def _assert_patient_access(patient: Patient, current_user: User) -> None:
    OrganizationService.assert_org_access(current_user, patient.organization_id)
    role_low = current_user.role.lower()
    if role_low in {"super_admin", "org_admin", "admin"}:
        return
    if patient.created_by == current_user.id or patient.assigned_doctor_id == current_user.id:
        return
    raise MammoSenseAPIError(
        detail="You do not have permission to access this patient record.",
        status_code=403,
        error_code="PATIENT_ACCESS_DENIED",
    )


@router.post("", response_model=PatientSummaryResponse, status_code=201)
def create_patient(
    payload: CreatePatientRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> PatientSummaryResponse:
    """Create a unique patient record owned by the authenticated clinician inside their organization."""
    PermissionService.require_permission(db, current_user.role, "CREATE_PATIENT")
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
        organization_id=current_user.organization_id,
        department_id=payload.department_id or current_user.department_id,
        assigned_doctor_id=payload.assigned_doctor_id or current_user.id,
    )
    AuditService.record_event(
        db,
        organization_id=patient.organization_id,
        user_id=current_user.id,
        user_email=current_user.email,
        user_role=current_user.role,
        action="PATIENT_CREATED",
        resource_type="patient",
        resource_id=patient.id,
        ip_address=_client_ip(request),
        detail={"patient_identifier": patient.patient_identifier},
    )
    logger.info("Created patient_id=%s ident=%s org=%s", patient.id, patient.patient_identifier, patient.organization_id)
    return PatientSummaryResponse(
        id=patient.id,
        patient_identifier=patient.patient_identifier,
        created_by=patient.created_by,
        organization_id=patient.organization_id,
        department_id=patient.department_id,
        assigned_doctor_id=patient.assigned_doctor_id,
        status=patient.status,
        notes=patient.notes,
        created_at=patient.created_at,
        case_count=0,
        latest_case_at=None,
    )


@router.get("", response_model=List[PatientSummaryResponse])
def list_patients(
    search: Optional[str] = Query(None, description="Optional case-insensitive identifier or notes filter."),
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> List[PatientSummaryResponse]:
    """List persisted patients scoped strictly by organization and clinical ownership."""
    PermissionService.require_permission(db, current_user.role, "VIEW_PATIENT")
    role_low = current_user.role.lower()
    rows = PatientRepository.list_for_user(
        db,
        user_id=current_user.id,
        include_all=role_low in {"super_admin", "org_admin", "admin"},
        organization_id=None if role_low == "super_admin" else current_user.organization_id,
        search=search,
    )
    return [
        PatientSummaryResponse(
            id=item["patient"].id,
            patient_identifier=item["patient"].patient_identifier,
            created_by=item["patient"].created_by,
            organization_id=item["patient"].organization_id,
            department_id=item["patient"].department_id,
            assigned_doctor_id=item["patient"].assigned_doctor_id,
            status=item["patient"].status,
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
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> PatientDetailResponse:
    """Retrieve a single patient along with all linked clinical cases."""
    PermissionService.require_permission(db, current_user.role, "VIEW_PATIENT")
    patient = PatientRepository.get_by_id(db, patient_id)
    if patient is None:
        raise ResourceNotFoundError(f"Patient {patient_id!r} not found.", error_code="PATIENT_NOT_FOUND")
    _assert_patient_access(patient, current_user)

    role_low = current_user.role.lower()
    case_rows = CaseRepository.list_for_user(
        db,
        user_id=current_user.id,
        include_all=role_low in {"super_admin", "org_admin", "admin"},
        organization_id=None if role_low == "super_admin" else current_user.organization_id,
        patient_id=patient.id,
    )
    cases = [
        CaseSummaryResponse(
            id=item["case"].id,
            patient_id=item["case"].patient_id,
            patient_identifier=item["patient_identifier"],
            created_by=item["case"].created_by,
            organization_id=item["case"].organization_id,
            department_id=item["case"].department_id,
            assigned_doctor_id=item["case"].assigned_doctor_id,
            assigned_radiologist_id=item["case"].assigned_radiologist_id,
            available_modalities=item["case"].available_modalities,
            task_type=item["case"].task_type,
            status=item["case"].status,
            workflow_stage=item["case"].workflow_stage,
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
        organization_id=patient.organization_id,
        department_id=patient.department_id,
        assigned_doctor_id=patient.assigned_doctor_id,
        status=patient.status,
        notes=patient.notes,
        created_at=patient.created_at,
        cases=cases,
    )


@router.delete("/{patient_id}", response_model=DeletePatientResponse)
def delete_patient(
    patient_id: str,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> DeletePatientResponse:
    """Delete a patient record and cascade all linked cases and diagnostic reports."""
    PermissionService.require_permission(db, current_user.role, "VIEW_PATIENT")
    patient = PatientRepository.get_by_id(db, patient_id)
    if patient is None:
        raise ResourceNotFoundError(f"Patient {patient_id!r} not found.", error_code="PATIENT_NOT_FOUND")
    _assert_patient_access(patient, current_user)
    deleted = PatientRepository.delete(db, patient_id)
    AuditService.record_event(
        db,
        organization_id=patient.organization_id,
        user_id=current_user.id,
        user_email=current_user.email,
        user_role=current_user.role,
        action="PATIENT_DELETED",
        resource_type="patient",
        resource_id=patient_id,
        ip_address=_client_ip(request),
    )
    logger.info("Deleted patient_id=%s by user_id=%s", patient_id, current_user.id)
    return DeletePatientResponse(deleted=deleted, patient_id=patient_id)
