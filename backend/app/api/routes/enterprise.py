"""Enterprise Hospital SaaS API Routes: Organizations, Departments, RBAC, Workflow, Collaboration & Audit."""

from __future__ import annotations

import sqlite3
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Query, Request

from ...auth import get_current_user
from ...core.exceptions import MammoSenseAPIError
from ...database.models import User
from ...database.session import get_db
from ...schemas import (
    AssignCaseRequest,
    AssignDepartmentMemberRequest,
    CaseCommentItem,
    CaseTimelineEventItem,
    ClinicalNoteItem,
    CreateCaseCommentRequest,
    CreateClinicalNoteRequest,
    CreateDepartmentRequest,
    CreateOrganizationRequest,
    DepartmentSummary,
    EnterpriseAuditLogItem,
    EnterpriseWorkspaceResponse,
    InviteUserRequest,
    NotificationItem,
    OrganizationSummary,
    OrganizationUserItem,
    PermissionMatrixResponse,
    ReviewCaseRequest,
    UpdateOrganizationRequest,
    UpdatePermissionsRequest,
)
from ...services.audit_service import AuditService
from ...services.notification_service import NotificationService
from ...services.organization_service import OrganizationService
from ...services.permission_service import PermissionService
from ...services.workflow_service import WorkflowService

router = APIRouter(tags=["Enterprise Hospital SaaS"])


def _client_ip(request: Request) -> str:
    return (
        request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        or (request.client.host if request.client else "unknown")
    )


# ---------------------------------------------------------------------------
# Organizations (Multi-Tenancy)
# ---------------------------------------------------------------------------

@router.post("/organizations", response_model=OrganizationSummary, status_code=201)
def create_organization(
    payload: CreateOrganizationRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> OrganizationSummary:
    """Create a new isolated hospital / clinical institution organization."""
    if current_user.role.lower() not in {"super_admin", "org_admin", "admin"}:
        PermissionService.require_permission(db, current_user.role, "MANAGE_ORGANIZATIONS")
    org = OrganizationService.create_organization(
        db,
        name=payload.name,
        org_type=payload.org_type,
        hospital_code=payload.hospital_code,
        address=payload.address,
        contact_info=payload.contact_info,
        subscription_plan=payload.subscription_plan,
        created_by=current_user.id,
    )
    AuditService.record_event(
        db,
        organization_id=org["id"],
        user_id=current_user.id,
        user_email=current_user.email,
        user_role=current_user.role,
        action="ORGANIZATION_CREATED",
        resource_type="organization",
        resource_id=org["id"],
        ip_address=_client_ip(request),
        detail={"hospital_code": org["hospital_code"], "name": org["name"]},
    )
    return OrganizationSummary(**org)


@router.get("/organizations", response_model=List[OrganizationSummary])
def list_organizations(
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> List[OrganizationSummary]:
    """List organizations visible to caller (all for super_admin, own org otherwise)."""
    rows = OrganizationService.list_organizations(db, current_user)
    return [OrganizationSummary(**r) for r in rows]


@router.get("/organizations/{org_id}", response_model=OrganizationSummary)
def get_organization_detail(
    org_id: str,
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> OrganizationSummary:
    """Retrieve a single organization dashboard summary (enforcing strict tenant isolation)."""
    OrganizationService.assert_org_access(current_user, org_id)
    org = OrganizationService.get_organization(db, org_id)
    return OrganizationSummary(**org)


@router.patch("/organizations/{org_id}", response_model=OrganizationSummary)
def update_organization(
    org_id: str,
    payload: UpdateOrganizationRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> OrganizationSummary:
    """Update organization status or subscription metadata."""
    OrganizationService.assert_org_access(current_user, org_id)
    if current_user.role.lower() not in {"super_admin", "org_admin", "admin"}:
        PermissionService.require_permission(db, current_user.role, "MANAGE_ORGANIZATIONS")
    org = OrganizationService.update_organization(
        db,
        org_id=org_id,
        status=payload.status,
        subscription_plan=payload.subscription_plan,
        address=payload.address,
        contact_info=payload.contact_info,
    )
    AuditService.record_event(
        db,
        organization_id=org_id,
        user_id=current_user.id,
        user_email=current_user.email,
        user_role=current_user.role,
        action="ORGANIZATION_UPDATED",
        resource_type="organization",
        resource_id=org_id,
        ip_address=_client_ip(request),
        detail={"status": org["status"]},
    )
    return OrganizationSummary(**org)


# ---------------------------------------------------------------------------
# Departments
# ---------------------------------------------------------------------------

@router.post("/departments", response_model=DepartmentSummary, status_code=201)
def create_department(
    payload: CreateDepartmentRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> DepartmentSummary:
    """Create a hospital department (Radiology, Oncology, Pathology, Research) in caller's organization."""
    PermissionService.require_permission(db, current_user.role, "MANAGE_DEPARTMENTS")
    target_org = (
        payload.organization_id
        if (current_user.role.lower() == "super_admin" and payload.organization_id)
        else current_user.organization_id
    )
    OrganizationService.assert_org_access(current_user, target_org)
    dept = OrganizationService.create_department(
        db,
        organization_id=target_org,
        name=payload.name,
        head_user_id=payload.head_user_id,
        description=payload.description,
    )
    AuditService.record_event(
        db,
        organization_id=target_org,
        user_id=current_user.id,
        user_email=current_user.email,
        user_role=current_user.role,
        action="DEPARTMENT_CREATED",
        resource_type="department",
        resource_id=dept["id"],
        ip_address=_client_ip(request),
        detail={"name": dept["name"]},
    )
    return DepartmentSummary(**dept)


@router.get("/departments", response_model=List[DepartmentSummary])
def list_departments(
    organization_id: Optional[str] = Query(None),
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> List[DepartmentSummary]:
    """List departments scoped to caller's organization."""
    if organization_id:
        OrganizationService.assert_org_access(current_user, organization_id)
    rows = OrganizationService.list_departments(db, current_user, organization_id=organization_id)
    return [DepartmentSummary(**d) for d in rows]


@router.delete("/departments/{dept_id}")
def delete_department(
    dept_id: str,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> Dict[str, Any]:
    """Remove a department from caller's organization."""
    PermissionService.require_permission(db, current_user.role, "MANAGE_DEPARTMENTS")
    dept = OrganizationService.get_department(db, dept_id)
    deleted = OrganizationService.delete_department(db, dept_id, current_user)
    AuditService.record_event(
        db,
        organization_id=dept["organization_id"],
        user_id=current_user.id,
        user_email=current_user.email,
        user_role=current_user.role,
        action="DEPARTMENT_DELETED",
        resource_type="department",
        resource_id=dept_id,
        ip_address=_client_ip(request),
    )
    return {"deleted": deleted, "department_id": dept_id}


@router.post("/departments/{dept_id}/members", response_model=DepartmentSummary)
def assign_department_member(
    dept_id: str,
    payload: AssignDepartmentMemberRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> DepartmentSummary:
    """Assign a clinician/staff user to a department within the same organization."""
    PermissionService.require_permission(db, current_user.role, "MANAGE_DEPARTMENTS")
    dept = OrganizationService.assign_user_to_department(db, dept_id, payload.user_id, current_user)
    AuditService.record_event(
        db,
        organization_id=dept["organization_id"],
        user_id=current_user.id,
        user_email=current_user.email,
        user_role=current_user.role,
        action="DEPARTMENT_MEMBER_ASSIGNED",
        resource_type="department",
        resource_id=dept_id,
        ip_address=_client_ip(request),
        detail={"assigned_user_id": payload.user_id},
    )
    return DepartmentSummary(**dept)


# ---------------------------------------------------------------------------
# Users & Invites + Dynamic Permission Matrix
# ---------------------------------------------------------------------------

@router.get("/users", response_model=List[OrganizationUserItem])
def list_organization_users(
    organization_id: Optional[str] = Query(None),
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> List[OrganizationUserItem]:
    """List users inside caller's organization (used for User Management and Case Assignment)."""
    if organization_id:
        OrganizationService.assert_org_access(current_user, organization_id)
    rows = OrganizationService.list_users(db, current_user, organization_id=organization_id)
    return [OrganizationUserItem(**u) for u in rows]


@router.post("/users/invite", response_model=OrganizationUserItem, status_code=201)
def invite_user(
    payload: InviteUserRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> OrganizationUserItem:
    """Invite / onboard a new healthcare specialist into caller's organization."""
    PermissionService.require_permission(db, current_user.role, "MANAGE_USERS")
    if payload.organization_id:
        OrganizationService.assert_org_access(current_user, payload.organization_id)
    created = OrganizationService.invite_user(
        db,
        actor=current_user,
        name=payload.name,
        email=payload.email,
        password=payload.password,
        role=payload.role,
        organization_id=payload.organization_id,
        department_id=payload.department_id,
    )
    AuditService.record_event(
        db,
        organization_id=created["organization_id"],
        user_id=current_user.id,
        user_email=current_user.email,
        user_role=current_user.role,
        action="USER_INVITED",
        resource_type="user",
        resource_id=created["id"],
        ip_address=_client_ip(request),
        detail={"invited_email": created["email"], "role": created["role"]},
    )
    return OrganizationUserItem(**created)


@router.get("/permissions", response_model=PermissionMatrixResponse)
def get_permissions_matrix(
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> PermissionMatrixResponse:
    """Return full healthcare role-permission matrix."""
    _ = current_user
    matrix = PermissionService.get_permission_matrix(db)
    return PermissionMatrixResponse(**matrix)  # type: ignore[arg-type]


@router.post("/permissions/update")
def update_role_permissions(
    payload: UpdatePermissionsRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> Dict[str, Any]:
    """Update granted permissions for a healthcare role (Admin / Super Admin)."""
    PermissionService.require_permission(db, current_user.role, "MANAGE_PERMISSIONS")
    updated = PermissionService.update_role_permissions(db, payload.role, payload.permissions)
    AuditService.record_event(
        db,
        organization_id=current_user.organization_id,
        user_id=current_user.id,
        user_email=current_user.email,
        user_role=current_user.role,
        action="PERMISSION_CHANGED",
        resource_type="role_permission",
        resource_id=payload.role,
        ip_address=_client_ip(request),
        detail={"permissions": updated["permissions"]},
    )
    return updated


# ---------------------------------------------------------------------------
# Case Assignment, Review Lifecycle, Clinical Notes, Comments & Timeline
# ---------------------------------------------------------------------------

@router.post("/cases/{case_id}/assign")
def assign_case(
    case_id: str,
    payload: AssignCaseRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> Dict[str, Any]:
    """Assign a clinical case to a Doctor, Radiologist, or Nurse within the same organization."""
    return WorkflowService.assign_case(
        db,
        case_id=case_id,
        actor=current_user,
        assigned_to_user_id=payload.assigned_to_user_id,
        department_id=payload.department_id,
        role_focus=payload.role_focus,
        notes=payload.notes,
        ip_address=_client_ip(request),
    )


@router.post("/cases/{case_id}/review")
def review_case(
    case_id: str,
    payload: ReviewCaseRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> Dict[str, Any]:
    """Record Doctor/Radiologist clinical review, approval, or archive decision."""
    return WorkflowService.review_case(
        db,
        case_id=case_id,
        actor=current_user,
        decision=payload.decision,
        review_notes=payload.review_notes,
        ip_address=_client_ip(request),
    )


@router.post("/cases/{case_id}/notes", response_model=ClinicalNoteItem, status_code=201)
def add_case_note(
    case_id: str,
    payload: CreateClinicalNoteRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> ClinicalNoteItem:
    """Create a structured versioned clinical, radiology, research, or review note."""
    note = WorkflowService.add_note(
        db,
        case_id=case_id,
        actor=current_user,
        note_type=payload.note_type,
        content=payload.content,
        visibility=payload.visibility,
        ip_address=_client_ip(request),
    )
    return ClinicalNoteItem(**note)


@router.get("/cases/{case_id}/notes", response_model=List[ClinicalNoteItem])
def get_case_notes(
    case_id: str,
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> List[ClinicalNoteItem]:
    """List clinical notes visible to the caller within the case's organization."""
    rows = WorkflowService.list_notes(db, case_id=case_id, actor=current_user)
    return [ClinicalNoteItem(**r) for r in rows]


@router.post("/cases/{case_id}/comments", response_model=CaseCommentItem, status_code=201)
def add_case_comment(
    case_id: str,
    payload: CreateCaseCommentRequest,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> CaseCommentItem:
    """Post an organization-private discussion comment with optional @mentions."""
    cm = WorkflowService.add_comment(
        db,
        case_id=case_id,
        actor=current_user,
        content=payload.content,
        parent_comment_id=payload.parent_comment_id,
        mentions=payload.mentions,
        is_internal=payload.is_internal,
        ip_address=_client_ip(request),
    )
    return CaseCommentItem(**cm)


@router.get("/cases/{case_id}/comments", response_model=List[CaseCommentItem])
def list_case_comments(
    case_id: str,
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> List[CaseCommentItem]:
    """List organization-private discussion comments on a clinical case."""
    rows = WorkflowService.list_comments(db, case_id=case_id, actor=current_user)
    return [CaseCommentItem(**r) for r in rows]


@router.get("/cases/{case_id}/timeline", response_model=List[CaseTimelineEventItem])
def get_case_timeline(
    case_id: str,
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> List[CaseTimelineEventItem]:
    """Return chronological lifecycle events for a clinical case."""
    rows = WorkflowService.get_case_timeline(db, case_id=case_id, actor=current_user)
    return [CaseTimelineEventItem(**r) for r in rows]


# ---------------------------------------------------------------------------
# Audit Trail, Notifications & Personalized Enterprise Workspace
# ---------------------------------------------------------------------------

@router.get("/audit/logs", response_model=List[EnterpriseAuditLogItem])
def get_enterprise_audit_logs(
    action: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    organization_id: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> List[EnterpriseAuditLogItem]:
    """Return enterprise compliance audit logs (strictly isolated to caller's organization unless super_admin)."""
    PermissionService.require_permission(db, current_user.role, "VIEW_AUDIT_LOGS")
    if organization_id:
        OrganizationService.assert_org_access(current_user, organization_id)
    rows = AuditService.query_logs(
        db,
        organization_id=organization_id or current_user.organization_id,
        include_all_orgs=(current_user.role.lower() == "super_admin" and not organization_id),
        action=action,
        search=search,
        limit=limit,
    )
    return [EnterpriseAuditLogItem(**r) for r in rows]


@router.get("/notifications", response_model=List[NotificationItem])
def list_notifications(
    limit: int = Query(30, ge=1, le=100),
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> List[NotificationItem]:
    """Return user's in-app clinical collaboration & review notifications."""
    rows = NotificationService.list_for_user(db, current_user.id, limit=limit)
    return [NotificationItem(**r) for r in rows]


@router.post("/notifications/{notification_id}/read")
def mark_notification_read(
    notification_id: str,
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> Dict[str, Any]:
    """Mark an in-app notification as read."""
    ok = NotificationService.mark_read(db, notification_id, current_user.id)
    return {"marked_read": ok, "notification_id": notification_id}


@router.get("/workspace/enterprise", response_model=EnterpriseWorkspaceResponse)
def get_enterprise_workspace(
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> EnterpriseWorkspaceResponse:
    """Return role-personalized hospital workspace (assigned cases, pending reviews, notifications, activity)."""
    if current_user.role.lower() in {"demo_user", "guest"}:
        raise MammoSenseAPIError("Read-only demo role does not maintain a clinical workspace.", status_code=403, error_code="FORBIDDEN_ROLE")
    ws = WorkflowService.get_enterprise_workspace(db, current_user)
    return EnterpriseWorkspaceResponse(**ws)
