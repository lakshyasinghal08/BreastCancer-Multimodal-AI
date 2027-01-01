"""Authentication endpoints: registration, login, logout, and current operator profile."""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from ...auth import (
    create_access_token,
    decode_access_token,
    get_current_user,
    hash_password,
    verify_password,
)
from ...auth.jwt import AuthenticationError
from ...core.config import get_settings
from ...core.exceptions import MammoSenseAPIError, PayloadValidationError
from ...core.logging import get_logger
from ...database.models import RevokedTokenRepository, User, UserRepository
from ...database.session import get_db
from ...schemas import (
    AuthTokenResponse,
    LoginRequest,
    LogoutResponse,
    RegisterRequest,
    UserPublic,
)
from ...services.audit_service import AuditService
from ...services.organization_service import OrganizationService
from ...services.permission_service import PermissionService

logger = get_logger("mammosense.auth")
router = APIRouter(prefix="/auth", tags=["Authentication"])

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


def _client_ip(request: Optional[Request]) -> str:
    if request is None:
        return "unknown"
    return (
        request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        or (request.client.host if request.client else "unknown")
    )


def _to_user_public(db: sqlite3.Connection, user: User) -> UserPublic:
    org_name = None
    dept_name = None
    try:
        org_name = OrganizationService.get_organization(db, user.organization_id)["name"]
    except Exception:
        org_name = None
    if user.department_id:
        try:
            dept_name = OrganizationService.get_department(db, user.department_id)["name"]
        except Exception:
            dept_name = None
    perms = PermissionService.get_role_permissions(db, user.role)
    return UserPublic(
        id=user.id,
        name=user.name,
        email=user.email,
        role=user.role,
        organization_id=user.organization_id,
        organization_name=org_name,
        department_id=user.department_id,
        department_name=dept_name,
        status=user.status,
        permissions=perms,
        created_at=user.created_at,
    )


@router.post("/register", response_model=AuthTokenResponse, status_code=201)
def register(
    payload: RegisterRequest,
    request: Request,
    db: sqlite3.Connection = Depends(get_db),
) -> AuthTokenResponse:
    """Register a healthcare operator with optional hospital/organization creation or tenant assignment."""
    email_clean = payload.email.strip().lower()
    if not _EMAIL_RE.match(email_clean):
        raise PayloadValidationError("Please provide a valid email address.", status_code=422, error_code="INVALID_EMAIL")

    settings = get_settings()
    role_clean = payload.role.strip().lower()
    if role_clean not in settings.allowed_roles:
        raise PayloadValidationError(
            f"Unsupported role {payload.role!r}. Allowed: {', '.join(settings.allowed_roles)}.",
            status_code=422,
            error_code="INVALID_ROLE",
        )

    existing = UserRepository.get_by_email(db, email_clean)
    if existing is not None:
        raise MammoSenseAPIError(
            detail="An account with this email already exists.",
            status_code=409,
            error_code="EMAIL_ALREADY_REGISTERED",
        )

    try:
        pw_hash = hash_password(payload.password)
    except ValueError as exc:
        raise PayloadValidationError(str(exc), status_code=422, error_code="WEAK_PASSWORD") from exc

    target_org_id = "org-default"
    if payload.organization_id and payload.organization_id.strip():
        org_info = OrganizationService.get_organization(db, payload.organization_id.strip())
        target_org_id = org_info["id"]
    elif payload.organization_name and payload.organization_name.strip():
        code = (payload.hospital_code or f"HOSP-{email_clean.split('@')[0][:6]}").strip().upper()
        # Reuse existing organization if hospital_code matches, else create isolated organization
        found_org = db.execute("SELECT id FROM organizations WHERE hospital_code = ?", (code,)).fetchone()
        if found_org is not None:
            target_org_id = str(found_org["id"])
        else:
            created_org = OrganizationService.create_organization(
                db,
                name=payload.organization_name.strip(),
                org_type="hospital",
                hospital_code=code,
                address=None,
                contact_info=email_clean,
                subscription_plan="enterprise",
                created_by=None,
            )
            target_org_id = created_org["id"]

    user = UserRepository.create(
        db,
        name=payload.name,
        email=email_clean,
        hashed_password=pw_hash,
        role=role_clean,
        organization_id=target_org_id,
        department_id=payload.department_id,
    )
    AuditService.record_event(
        db,
        organization_id=user.organization_id,
        user_id=user.id,
        user_email=user.email,
        user_role=user.role,
        action="USER_REGISTERED",
        resource_type="user",
        resource_id=user.id,
        ip_address=_client_ip(request),
    )
    token, expires_in = create_access_token(
        subject=user.id,
        email=user.email,
        role=user.role,
        name=user.name,
    )
    logger.info("Registered user_id=%s role=%s org=%s", user.id, user.role, user.organization_id)
    return AuthTokenResponse(access_token=token, expires_in=expires_in, user=_to_user_public(db, user))


@router.post("/login", response_model=AuthTokenResponse)
def login(
    payload: LoginRequest,
    request: Request,
    db: sqlite3.Connection = Depends(get_db),
) -> AuthTokenResponse:
    """Authenticate an operator with email and password and issue a signed JWT bearer token."""
    user = UserRepository.get_by_email(db, payload.email)
    if user is None or not verify_password(payload.password, user.hashed_password):
        AuditService.record_event(
            db,
            organization_id="org-default",
            user_id=user.id if user else None,
            user_email=payload.email.strip().lower(),
            user_role=user.role if user else None,
            action="LOGIN_FAILED",
            resource_type="auth",
            ip_address=_client_ip(request),
            status="denied",
        )
        raise AuthenticationError("Invalid email or password.", error_code="INVALID_CREDENTIALS")

    AuditService.record_event(
        db,
        organization_id=user.organization_id,
        user_id=user.id,
        user_email=user.email,
        user_role=user.role,
        action="LOGIN",
        resource_type="auth",
        resource_id=user.id,
        ip_address=_client_ip(request),
    )
    token, expires_in = create_access_token(
        subject=user.id,
        email=user.email,
        role=user.role,
        name=user.name,
    )
    logger.info("User signed in user_id=%s role=%s org=%s", user.id, user.role, user.organization_id)
    return AuthTokenResponse(access_token=token, expires_in=expires_in, user=_to_user_public(db, user))


_bearer_for_logout = HTTPBearer(auto_error=False)


@router.post("/logout", response_model=LogoutResponse)
def logout(
    request: Request,
    current_user: User = Depends(get_current_user),
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_for_logout),
    db: sqlite3.Connection = Depends(get_db),
) -> LogoutResponse:
    """Revoke the active bearer JWT server-side and acknowledge clinical sign-out."""
    if credentials is not None and credentials.credentials:
        claims = decode_access_token(credentials.credentials)
        jti = str(claims.get("jti") or "")
        exp_ts = claims.get("exp")
        if jti:
            exp_iso = (
                datetime.fromtimestamp(float(exp_ts), tz=timezone.utc).isoformat()
                if exp_ts is not None
                else datetime.now(timezone.utc).isoformat()
            )
            RevokedTokenRepository.revoke(db, jti, exp_iso)
    AuditService.record_event(
        db,
        organization_id=current_user.organization_id,
        user_id=current_user.id,
        user_email=current_user.email,
        user_role=current_user.role,
        action="LOGOUT",
        resource_type="auth",
        resource_id=current_user.id,
        ip_address=_client_ip(request),
    )
    logger.info("User signed out and token revoked user_id=%s", current_user.id)
    return LogoutResponse(detail="Signed out successfully. Active token invalidated.")


@router.get("/me", response_model=UserPublic)
def get_me(
    current_user: User = Depends(get_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> UserPublic:
    """Return the authenticated operator profile with organization and granted permissions."""
    return _to_user_public(db, current_user)
