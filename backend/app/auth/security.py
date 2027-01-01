"""Cryptographic salted PBKDF2-HMAC-SHA256 password hashing (never stores plaintext)."""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets

_PBKDF2_ALGORITHM = "sha256"
_PBKDF2_ITERATIONS = 310_000
_SALT_BYTES = 16
_SCHEME_PREFIX = "pbkdf2_sha256"


def validate_password_policy(plain_password: str) -> None:
    """Enforce healthcare-grade password complexity (>=8 chars, upper, lower, digit)."""
    if not plain_password or len(plain_password) < 8:
        raise ValueError("Password must be at least 8 characters long.")
    if not any(ch.isupper() for ch in plain_password):
        raise ValueError("Password must contain at least one uppercase letter.")
    if not any(ch.islower() for ch in plain_password):
        raise ValueError("Password must contain at least one lowercase letter.")
    if not any(ch.isdigit() for ch in plain_password):
        raise ValueError("Password must contain at least one numeric digit.")


def hash_password(plain_password: str) -> str:
    """Hash a plain-text password using a cryptographically random 16-byte salt."""
    validate_password_policy(plain_password)
    salt = secrets.token_bytes(_SALT_BYTES)
    dk = hashlib.pbkdf2_hmac(
        _PBKDF2_ALGORITHM,
        plain_password.encode("utf-8"),
        salt,
        _PBKDF2_ITERATIONS,
    )
    salt_b64 = base64.b64encode(salt).decode("ascii")
    dk_b64 = base64.b64encode(dk).decode("ascii")
    return f"{_SCHEME_PREFIX}${_PBKDF2_ITERATIONS}${salt_b64}${dk_b64}"


def verify_password(plain_password: str, stored_hash: str) -> bool:
    """Constant-time password verification against stored PBKDF2 hash."""
    try:
        scheme, iter_str, salt_b64, expected_b64 = stored_hash.split("$", 3)
        if scheme != _SCHEME_PREFIX:
            return False
        iterations = int(iter_str)
        salt = base64.b64decode(salt_b64.encode("ascii"))
        expected_dk = base64.b64decode(expected_b64.encode("ascii"))
    except Exception:
        return False

    candidate_dk = hashlib.pbkdf2_hmac(
        _PBKDF2_ALGORITHM,
        plain_password.encode("utf-8"),
        salt,
        iterations,
    )
    return hmac.compare_digest(candidate_dk, expected_dk)
