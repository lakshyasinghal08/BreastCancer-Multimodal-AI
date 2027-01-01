"""Pydantic schemas for Authentication, RBAC, Patients, Clinical Cases, and Diagnostic Reports."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

UserRoleLiteral = Literal[
    "super_admin",
    "org_admin",
    "admin",
    "doctor",
    "radiologist",
    "researcher",
    "nurse",
    "demo_user",
    "guest",
]
TaskTypeLiteral = Literal["diagnosis", "t_stage", "survival"]
CaseStatusLiteral = Literal[
    "created",
    "analyzed",
    "reviewed",
    "archived",
    "new",
    "assigned",
    "processing",
    "ai_completed",
    "under_review",
    "approved",
]


class RegisterRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field(..., min_length=8, max_length=128)
    role: UserRoleLiteral = Field("doctor", description="Healthcare workspace role")
    organization_id: Optional[str] = Field(None, max_length=120)
    organization_name: Optional[str] = Field(None, max_length=160)
    hospital_code: Optional[str] = Field(None, max_length=64)
    department_id: Optional[str] = Field(None, max_length=120)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=1, max_length=128)


class UserPublic(BaseModel):
    id: str
    name: str
    email: str
    role: str
    organization_id: str = "org-default"
    organization_name: Optional[str] = None
    department_id: Optional[str] = None
    department_name: Optional[str] = None
    status: str = "active"
    permissions: List[str] = Field(default_factory=list)
    created_at: str


class AuthTokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    user: UserPublic


class LogoutResponse(BaseModel):
    status: str = "logged_out"
    detail: str


class CreatePatientRequest(BaseModel):
    patient_identifier: str = Field(..., min_length=2, max_length=120)
    notes: Optional[str] = Field(None, max_length=1000)
    department_id: Optional[str] = Field(None, max_length=120)
    assigned_doctor_id: Optional[str] = Field(None, max_length=120)


class PatientSummaryResponse(BaseModel):
    id: str
    patient_identifier: str
    created_by: str
    organization_id: str = "org-default"
    department_id: Optional[str] = None
    assigned_doctor_id: Optional[str] = None
    status: str = "active"
    notes: Optional[str] = None
    created_at: str
    case_count: int = 0
    latest_case_at: Optional[str] = None


class DeletePatientResponse(BaseModel):
    deleted: bool
    patient_id: str


class CreateCaseRequest(BaseModel):
    patient_id: Optional[str] = None
    patient_identifier: Optional[str] = Field(None, min_length=2, max_length=120)
    task_type: TaskTypeLiteral = "diagnosis"
    available_modalities: List[str] = Field(default_factory=list)
    notes: Optional[str] = Field(None, max_length=1000)
    department_id: Optional[str] = Field(None, max_length=120)
    assigned_doctor_id: Optional[str] = Field(None, max_length=120)
    assigned_radiologist_id: Optional[str] = Field(None, max_length=120)


class UpdateCaseRequest(BaseModel):
    status: Optional[CaseStatusLiteral] = None
    task_type: Optional[TaskTypeLiteral] = None
    available_modalities: Optional[List[str]] = None
    notes: Optional[str] = Field(None, max_length=1000)


class DiagnosticReportSummary(BaseModel):
    id: str
    case_id: str
    user_id: str
    modalities_used: List[str]
    missing_modalities: List[str] = Field(default_factory=list)
    prediction: str
    predicted_label: int
    confidence: float
    uncertainty: float
    triage_tier: str
    agreement_pct: float
    model_version: str
    latency_ms: float
    created_at: str
    task_type: Optional[str] = None
    case_status: Optional[str] = None
    patient_id: Optional[str] = None
    patient_identifier: Optional[str] = None


class DiagnosticReportDetail(DiagnosticReportSummary):
    result_summary: Optional[Dict[str, Any]] = None


class ExplainabilitySummaryResponse(BaseModel):
    report_id: str
    case_id: str
    patient_identifier: str
    task_type: str
    prediction: str
    confidence: float
    uncertainty: float
    agreement_pct: float
    triage_tier: str
    model_version: str
    latency_ms: float
    created_at: str
    dominant_modality: Optional[str] = None
    dominant_influence_pct: Optional[float] = None
    human_explanation: str
    modalities_used: List[str] = Field(default_factory=list)
    missing_modalities: List[str] = Field(default_factory=list)
    modality_breakdown: List[Dict[str, Any]] = Field(default_factory=list)
    tabular_attributions: List[Dict[str, Any]] = Field(default_factory=list)
    visual_xai_modalities: List[Dict[str, Any]] = Field(default_factory=list)
    result_summary: Optional[Dict[str, Any]] = None


class WorkspaceSummaryResponse(BaseModel):
    today_utc: str
    database_status: str
    model_version: str
    total_patients: int
    total_cases: int
    analyzed_cases: int
    reviewed_cases: int
    total_reports: int
    today_patients: int
    today_cases: int
    today_reports: int
    triage_counts: Dict[str, int] = Field(default_factory=dict)
    prediction_counts: Dict[str, int] = Field(default_factory=dict)
    recent_patients: List[PatientSummaryResponse] = Field(default_factory=list)
    recent_cases: List[CaseSummaryResponse] = Field(default_factory=list)
    recent_reports: List[DiagnosticReportSummary] = Field(default_factory=list)


class CaseSummaryResponse(BaseModel):
    id: str
    patient_id: str
    patient_identifier: str
    created_by: str
    organization_id: str = "org-default"
    department_id: Optional[str] = None
    assigned_doctor_id: Optional[str] = None
    assigned_radiologist_id: Optional[str] = None
    available_modalities: List[str]
    task_type: str
    status: str
    workflow_stage: str = "NEW"
    notes: Optional[str] = None
    created_at: str
    report_count: int = 0
    latest_report_id: Optional[str] = None
    latest_prediction: Optional[str] = None
    latest_confidence: Optional[float] = None
    latest_triage_tier: Optional[str] = None


class PatientDetailResponse(BaseModel):
    id: str
    patient_identifier: str
    created_by: str
    organization_id: str = "org-default"
    department_id: Optional[str] = None
    assigned_doctor_id: Optional[str] = None
    status: str = "active"
    notes: Optional[str] = None
    created_at: str
    cases: List[CaseSummaryResponse] = Field(default_factory=list)


class CaseDetailResponse(BaseModel):
    id: str
    patient_id: str
    patient_identifier: str
    created_by: str
    organization_id: str = "org-default"
    department_id: Optional[str] = None
    assigned_doctor_id: Optional[str] = None
    assigned_radiologist_id: Optional[str] = None
    available_modalities: List[str]
    task_type: str
    status: str
    workflow_stage: str = "NEW"
    reviewed_by: Optional[str] = None
    reviewed_at: Optional[str] = None
    approved_by: Optional[str] = None
    approved_at: Optional[str] = None
    notes: Optional[str] = None
    created_at: str
    reports: List[DiagnosticReportSummary] = Field(default_factory=list)


class DeleteCaseResponse(BaseModel):
    deleted: bool
    case_id: str
