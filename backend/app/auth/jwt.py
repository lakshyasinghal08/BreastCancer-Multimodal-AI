"""JWT token creation and signature verification using PyJWT."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Dict
import uuid

import jwt

from ..core.config import get_settings
from ..core.exceptions import MammoSenseAPIError


class AuthenticationError(MammoSenseAPIError):
    """Raised when JWT credentials are missing, malformed, or expired."""

    def __init__(self, detail: str = "Could not validate authentication credentials.", error_code: str = "UNAUTHORIZED") -> None:
        super().__init__(detail=detail, status_code=401, error_code=error_code)


def create_access_token(*, subject: str, email: str, role: str, name: str) -> tuple[str, int]:
    """Sign an HS256 JWT access token returning (token, expires_in_seconds)."""
    settings = get_settings()
    expires_seconds = int(settings.jwt_expire_minutes) * 60
    now = datetime.now(timezone.utc)
    payload: Dict[str, Any] = {
        "jti": uuid.uuid4().hex,
        "sub": subject,
        "email": email,
        "role": role,
        "name": name,
        "iat": now,
        "exp": now + timedelta(seconds=expires_seconds),
    }
    token = jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)
    return token, expires_seconds


def decode_access_token(token: str) -> Dict[str, Any]:
    """Decode and verify JWT signature and expiration."""
    settings = get_settings()
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
            options={"require": ["sub", "exp", "role"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationError("Authentication token has expired.", error_code="TOKEN_EXPIRED") from exc
    except jwt.InvalidTokenError as exc:
        raise AuthenticationError("Invalid authentication token.", error_code="INVALID_TOKEN") from exc
    return dict(payload)
