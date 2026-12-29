"""FastAPI authentication and Role-Based Access Control (RBAC) dependencies."""

from __future__ import annotations

import sqlite3
from typing import Callable, Optional

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from ..core.exceptions import MammoSenseAPIError
from ..database.models import RevokedTokenRepository, User, UserRepository
from ..database.session import get_db
from .jwt import AuthenticationError, decode_access_token

_bearer_optional = HTTPBearer(auto_error=False)


def _resolve_user_from_credentials(
    credentials: HTTPAuthorizationCredentials,
    db: sqlite3.Connection,
) -> User:
    if credentials.scheme.lower() != "bearer" or not credentials.credentials:
        raise AuthenticationError("Invalid authorization header scheme.", error_code="INVALID_AUTH_HEADER")
    claims = decode_access_token(credentials.credentials)
    jti = claims.get("jti")
    if jti and RevokedTokenRepository.is_revoked(db, str(jti)):
        raise AuthenticationError(
            "Authentication token has been revoked. Please sign in again.",
            error_code="TOKEN_REVOKED",
        )
    user = UserRepository.get_by_id(db, str(claims["sub"]))
    if user is None:
        raise AuthenticationError("Authenticated user account no longer exists.", error_code="USER_NOT_FOUND")
    return user


def get_optional_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_optional),
    db: sqlite3.Connection = Depends(get_db),
) -> Optional[User]:
    """Return authenticated User when a Bearer token is supplied, or None for anonymous callers."""
    if credentials is None:
        return None
    return _resolve_user_from_credentials(credentials, db)


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_optional),
    db: sqlite3.Connection = Depends(get_db),
) -> User:
    """Require a valid Bearer JWT and return the active User record."""
    if credentials is None or not credentials.credentials:
        raise AuthenticationError("Authentication required.", error_code="AUTH_REQUIRED")
    return _resolve_user_from_credentials(credentials, db)


def require_roles(*allowed_roles: str) -> Callable[[User], User]:
    """Return a FastAPI dependency enforcing membership in one of the specified clinical roles."""
    normalized = {r.strip().lower() for r in allowed_roles}

    def _role_guard(current_user: User = Depends(get_current_user)) -> User:
        if current_user.role.lower() not in normalized:
            raise MammoSenseAPIError(
                detail=f"Role {current_user.role!r} is not permitted for this operation.",
                status_code=403,
                error_code="FORBIDDEN_ROLE",
            )
        return current_user

    return _role_guard
