"""Authentication endpoints: registration, login, logout, and current operator profile."""

from __future__ import annotations

import re
import sqlite3
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends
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

logger = get_logger("mammosense.auth")
router = APIRouter(prefix="/auth", tags=["Authentication"])

_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$")


def _to_user_public(user: User) -> UserPublic:
    return UserPublic(
        id=user.id,
        name=user.name,
        email=user.email,
        role=user.role,
        created_at=user.created_at,
    )


@router.post("/register", response_model=AuthTokenResponse, status_code=201)
def register(payload: RegisterRequest, db: sqlite3.Connection = Depends(get_db)) -> AuthTokenResponse:
    """Register a new clinical operator (doctor, researcher, or admin) with salted PBKDF2 hash."""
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

    user = UserRepository.create(
        db,
        name=payload.name,
        email=email_clean,
        hashed_password=pw_hash,
        role=role_clean,
    )
    token, expires_in = create_access_token(
        subject=user.id,
        email=user.email,
        role=user.role,
        name=user.name,
    )
    logger.info("Registered user_id=%s role=%s", user.id, user.role)
    return AuthTokenResponse(access_token=token, expires_in=expires_in, user=_to_user_public(user))


@router.post("/login", response_model=AuthTokenResponse)
def login(payload: LoginRequest, db: sqlite3.Connection = Depends(get_db)) -> AuthTokenResponse:
    """Authenticate an operator with email and password and issue a signed JWT bearer token."""
    user = UserRepository.get_by_email(db, payload.email)
    if user is None or not verify_password(payload.password, user.hashed_password):
        raise AuthenticationError("Invalid email or password.", error_code="INVALID_CREDENTIALS")

    token, expires_in = create_access_token(
        subject=user.id,
        email=user.email,
        role=user.role,
        name=user.name,
    )
    logger.info("User signed in user_id=%s role=%s", user.id, user.role)
    return AuthTokenResponse(access_token=token, expires_in=expires_in, user=_to_user_public(user))


_bearer_for_logout = HTTPBearer(auto_error=False)


@router.post("/logout", response_model=LogoutResponse)
def logout(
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
    logger.info("User signed out and token revoked user_id=%s", current_user.id)
    return LogoutResponse(detail="Signed out successfully. Active token invalidated.")


@router.get("/me", response_model=UserPublic)
def get_me(current_user: User = Depends(get_current_user)) -> UserPublic:
    """Return the authenticated operator profile."""
    return _to_user_public(current_user)
