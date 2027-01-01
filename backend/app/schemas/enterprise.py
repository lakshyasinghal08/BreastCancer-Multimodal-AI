"""Enterprise Healthcare SaaS Pydantic schemas: Organizations, Departments, RBAC, Collaboration & Audit."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

OrgStatusLiteral = Literal["active", "inactive", "suspended"]
OrgTypeLiteral = Literal["hospital", "clinic", "research_institute", "diagnostic_center"]
NoteTypeLiteral = Literal["clinical", "radiology", "research", "review"]
NoteVisibilityLiteral = Literal["organization", "department", "private"]
ReviewDecisionLiteral = Literal["under_review", "approved", "revision_requested", "archived"]


class CreateOrganizationRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=160)
    org_type: OrgTypeLiteral = "hospital"
    hospital_code: str = Field(..., min_length=2, max_length=40)
    address: Optional[str] = Field(None, max_length=300)
    contact_info: Optional[str] = Field(None, max_length=200)
    subscription_plan: str = Field("enterprise", max_length=60)


class UpdateOrganizationRequest(BaseModel):
    status: Optional[OrgStatusLiteral] = None
    subscription_plan: Optional[str] = Field(None, max_length=60)
    address: Optional[str] = Field(None, max_length=300)
    contact_info: Optional[str] = Field(None, max_length=200)


class OrganizationSummary(BaseModel):
    id: str
    name: str
    org_type: str
    hospital_code: str
    address: Optional[str] = None
    contact_info: Optional[str] = None
    status: str
    subscription_plan: str
    created_by: Optional[str] = None
    created_at: str
    users_count: int = 0
    departments_count: int = 0
    patients_count: int = 0
    cases_count: int = 0
    reports_count: int = 0


class CreateDepartmentRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    organization_id: Optional[str] = None
    head_user_id: Optional[str] = None
    description: Optional[str] = Field(None, max_length=500)


class AssignDepartmentMemberRequest(BaseModel):
    user_id: str


class DepartmentSummary(BaseModel):
    id: str
    organization_id: str
    name: str
    head_user_id: Optional[str] = None
    head_user_name: Optional[str] = None
    description: Optional[str] = None
    created_at: str
    member_count: int = 0
    case_count: int = 0
    patient_count: int = 0
    members: List[Dict[str, Any]] = Field(default_factory=list)


class InviteUserRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=5, max_length=254)
    password: str = Field("TempPass123!", min_length=8, max_length=128)
    role: str = Field("doctor", max_length=40)
    organization_id: Optional[str] = None
    department_id: Optional[str] = None


class OrganizationUserItem(BaseModel):
    id: str
    name: str
    email: str
    role: str
    organization_id: str
    department_id: Optional[str] = None
    department_name: Optional[str] = None
    status: str
    invited_by: Optional[str] = None
    created_at: str


class PermissionMatrixResponse(BaseModel):
    all_permissions: List[str]
    roles: Dict[str, List[str]]
    role_descriptions: Dict[str, str]


class UpdatePermissionsRequest(BaseModel):
    role: str = Field(..., min_length=2, max_length=40)
    permissions: List[str] = Field(default_factory=list)


class AssignCaseRequest(BaseModel):
    assigned_to_user_id: str
    department_id: Optional[str] = None
    role_focus: Literal["doctor", "radiologist", "nurse"] = "doctor"
    notes: Optional[str] = Field(None, max_length=600)


class ReviewCaseRequest(BaseModel):
    decision: ReviewDecisionLiteral
    review_notes: str = Field(..., min_length=2, max_length=2000)


class CreateClinicalNoteRequest(BaseModel):
    note_type: NoteTypeLiteral = "clinical"
    content: str = Field(..., min_length=2, max_length=4000)
    visibility: NoteVisibilityLiteral = "organization"


class ClinicalNoteItem(BaseModel):
    id: str
    case_id: str
    organization_id: str
    author_id: str
    author_name: str
    author_role: str
    note_type: str
    content: str
    visibility: str
    version: int
    created_at: str
    updated_at: str


class CreateCaseCommentRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=2000)
    parent_comment_id: Optional[str] = None
    mentions: List[str] = Field(default_factory=list)
    is_internal: bool = True


class CaseCommentItem(BaseModel):
    id: str
    case_id: str
    organization_id: str
    author_id: str
    author_name: str
    author_role: str
    parent_comment_id: Optional[str] = None
    content: str
    mentions: List[str] = Field(default_factory=list)
    is_internal: bool
    created_at: str


class CaseTimelineEventItem(BaseModel):
    id: str
    case_id: str
    organization_id: str
    actor_id: Optional[str] = None
    actor_name: Optional[str] = None
    event_type: str
    title: str
    description: str
    metadata: Optional[Dict[str, Any]] = None
    created_at: str


class NotificationItem(BaseModel):
    id: str
    user_id: str
    organization_id: str
    title: str
    message: str
    resource_type: Optional[str] = None
    resource_id: Optional[str] = None
    is_read: bool
    created_at: str


class EnterpriseAuditLogItem(BaseModel):
    id: str
    organization_id: str
    user_id: Optional[str] = None
    user_email: Optional[str] = None
    user_role: Optional[str] = None
    action: str
    resource_type: str
    resource_id: Optional[str] = None
    ip_address: str
    status: str
    detail: Optional[Dict[str, Any]] = None
    created_at: str


class EnterpriseWorkspaceResponse(BaseModel):
    user_role: str
    organization_id: str
    organization_name: str
    department_id: Optional[str] = None
    department_name: Optional[str] = None
    permissions: List[str]
    today_cases_count: int
    high_risk_cases_count: int
    pending_reviews_count: int
    unread_notifications_count: int
    assigned_cases: List[Dict[str, Any]] = Field(default_factory=list)
    pending_reviews: List[Dict[str, Any]] = Field(default_factory=list)
    recent_activity: List[CaseTimelineEventItem] = Field(default_factory=list)
    notifications: List[NotificationItem] = Field(default_factory=list)
    recent_reports: List[Dict[str, Any]] = Field(default_factory=list)
