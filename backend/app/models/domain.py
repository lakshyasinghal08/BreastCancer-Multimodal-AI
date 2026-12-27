"""Domain entity schemas for upcoming Phase 2 persistence (no synthetic/seed rows)."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class UserRole(str, Enum):
    CLINICIAN = "clinician"
    RADIOLOGIST = "radiologist"
    ONCOLOGIST = "oncologist"
    RESEARCHER = "researcher"
    ADMIN = "admin"


class CaseStatus(str, Enum):
    DRAFT = "draft"
    VALIDATED = "validated"
    ANALYZED = "analyzed"
    REVIEWED = "reviewed"
    ARCHIVED = "archived"


class UserRecord(BaseModel):
    """Clinician / researcher workspace operator profile (database-ready contract)."""

    id: str
    email: str
    full_name: str
    role: UserRole = UserRole.CLINICIAN
    institution: Optional[str] = None
    is_active: bool = True
    created_at: datetime


class PatientRecord(BaseModel):
    """De-identified patient reference compatible with local namespaced patient IDs."""

    id: str
    external_patient_id: str = Field(..., description="De-identified study ID (e.g., TCGA-*, CLIN_*).")
    cohort_source: Optional[str] = None
    notes: Optional[str] = None
    created_by_user_id: Optional[str] = None
    created_at: datetime


class ModalitySubmissionRecord(BaseModel):
    """Single uploaded exam or structured record attached to a ClinicalCase."""

    id: str
    case_id: str
    modality_key: str
    source_type: str
    filename: Optional[str] = None
    sha256_digest: Optional[str] = None
    stored_uri: Optional[str] = None
    uploaded_at: datetime


class ClinicalCaseRecord(BaseModel):
    """Clinical analysis session linking patient inputs, availability mask, and status."""

    id: str
    patient_id: str
    created_by_user_id: str
    task_type: str
    status: CaseStatus = CaseStatus.DRAFT
    availability_mask: List[int] = Field(default_factory=lambda: [0, 0, 0, 0, 0, 0, 0])
    modalities: List[ModalitySubmissionRecord] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class DiagnosticReportRecord(BaseModel):
    """Immutable snapshot of a real PyTorch inference result & clinical recommendation."""

    id: str
    case_id: str
    model_checkpoint: str
    calibrated_probability: float
    mc_std: float
    triage_tier: str
    predicted_class: str
    attention_weights: Dict[str, float] = Field(default_factory=dict)
    report_payload: Dict[str, Any] = Field(default_factory=dict)
    clinician_notes: Optional[str] = None
    generated_at: datetime
