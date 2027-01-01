"""Centralized environment-driven configuration for the MammoSense backend."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional, Tuple

from src.utils.paths import get_environment_mode, get_project_root

_DEFAULT_DEV_CORS_ORIGINS: Tuple[str, ...] = (
    "http://127.0.0.1:5173",
    "http://localhost:5173",
    "http://127.0.0.1:4173",
    "http://localhost:4173",
    "http://127.0.0.1:3000",
    "http://localhost:3000",
)
_DEFAULT_DEV_JWT_SECRET = "mammosense-local-dev-jwt-secret-override-in-prod-32bytes"


def _load_dotenv_if_present() -> None:
    """Load key=value pairs from .env into os.environ without overwriting existing env vars."""
    root = get_project_root()
    for env_path in (root / ".env", root / "backend" / ".env"):
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


def _parse_cors_origins(
    raw_csv: str | None,
    extra_urls: Tuple[str | None, ...],
    default: Tuple[str, ...],
) -> Tuple[str, ...]:
    items = list(default)
    if raw_csv and raw_csv.strip():
        items.extend(part.strip().rstrip("/") for part in raw_csv.split(",") if part.strip())
    for url in extra_urls:
        if url and url.strip():
            norm = url.strip().rstrip("/")
            if norm and norm not in items:
                items.append(norm)
    deduped = tuple(dict.fromkeys(items))
    return deduped or default


def _parse_int(names: Tuple[str, ...], default: int, minimum: int = 1) -> int:
    for name in names:
        raw = os.environ.get(name)
        if raw is None or not raw.strip():
            continue
        try:
            return max(minimum, int(raw.strip()))
        except ValueError:
            continue
    return default


def _parse_optional_str(name: str) -> Optional[str]:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    return raw.strip()


@dataclass(frozen=True)
class BackendSettings:
    """Immutable runtime settings resolved from environment variables and defaults."""

    env: str = "development"
    app_name: str = "MammoSense CDSS API"
    app_version: str = "1.1.0"
    app_description: str = (
        "Missing-Modality-Resilient Breast Cancer Decision Support API "
        "powered by calibrated, explainable 7-modality adaptive gated fusion."
    )
    host: str = "0.0.0.0"
    port: int = 8000
    log_level: str = "INFO"
    cors_origins: Tuple[str, ...] = field(default_factory=lambda: _DEFAULT_DEV_CORS_ORIGINS)
    cors_origin_regex: Optional[str] = None
    database_url: str = "sqlite:///backend/data/mammosense.db"
    jwt_secret: str = _DEFAULT_DEV_JWT_SECRET
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 720
    device: str = "auto"
    experiments_dir: str = "outputs/final_experiments"
    checkpoint_rel: str = "multimodal/final_proposed_7mod.pt"
    artifacts_dir: str = "backend/artifacts"
    mc_passes: int = 20
    max_image_bytes: int = 26_214_400
    max_tabular_bytes: int = 2_097_152
    rate_limit_per_minute: int = 360
    gzip_minimum_size: int = 1024
    allowed_image_extensions: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    allowed_tasks: Tuple[str, ...] = ("diagnosis", "t_stage", "survival")
    allowed_roles: Tuple[str, ...] = (
        "super_admin",
        "org_admin",
        "admin",
        "doctor",
        "radiologist",
        "researcher",
        "nurse",
        "demo_user",
        "guest",
    )

    @property
    def uses_default_jwt_secret(self) -> bool:
        """Return True if the built-in local fallback JWT secret is still active."""
        return self.jwt_secret == _DEFAULT_DEV_JWT_SECRET

    @property
    def is_production(self) -> bool:
        return self.env.lower() == "production"


@lru_cache(maxsize=1)
def get_settings() -> BackendSettings:
    """Return cached BackendSettings parsed once from environment / optional .env files."""
    _load_dotenv_if_present()
    detected_env = get_environment_mode()
    default_host = "0.0.0.0" if detected_env == "production" else "127.0.0.1"
    default_origins = _DEFAULT_DEV_CORS_ORIGINS
    default_regex = r"^https://.*\.vercel\.app$" if detected_env == "production" else None
    configured_regex = _parse_optional_str("MAMMOSENSE_CORS_ORIGIN_REGEX")

    return BackendSettings(
        env=detected_env,
        app_name=os.environ.get("MAMMOSENSE_APP_NAME", "MammoSense CDSS API").strip() or "MammoSense CDSS API",
        app_version=os.environ.get("MAMMOSENSE_APP_VERSION", "1.1.0").strip() or "1.1.0",
        host=os.environ.get("MAMMOSENSE_HOST", default_host).strip() or default_host,
        port=_parse_int(("MAMMOSENSE_PORT", "PORT"), 8000, minimum=1),
        log_level=(os.environ.get("MAMMOSENSE_LOG_LEVEL", "INFO").strip() or "INFO").upper(),
        cors_origins=_parse_cors_origins(
            os.environ.get("MAMMOSENSE_CORS_ORIGINS"),
            (
                os.environ.get("MAMMOSENSE_FRONTEND_URL"),
                os.environ.get("FRONTEND_URL"),
                os.environ.get("RENDER_EXTERNAL_URL"),
            ),
            default_origins,
        ),
        cors_origin_regex=configured_regex if configured_regex is not None else default_regex,
        database_url=os.environ.get("MAMMOSENSE_DATABASE_URL", "sqlite:///backend/data/mammosense.db").strip()
        or "sqlite:///backend/data/mammosense.db",
        jwt_secret=os.environ.get("MAMMOSENSE_JWT_SECRET", _DEFAULT_DEV_JWT_SECRET).strip()
        or _DEFAULT_DEV_JWT_SECRET,
        jwt_algorithm=os.environ.get("MAMMOSENSE_JWT_ALGORITHM", "HS256").strip() or "HS256",
        jwt_expire_minutes=_parse_int(("MAMMOSENSE_JWT_EXPIRE_MINUTES",), 720, minimum=5),
        device=os.environ.get("MAMMOSENSE_DEVICE", "auto").strip() or "auto",
        experiments_dir=os.environ.get("MAMMOSENSE_EXPERIMENTS_DIR", "outputs/final_experiments").strip()
        or "outputs/final_experiments",
        checkpoint_rel=os.environ.get("MAMMOSENSE_CHECKPOINT_REL", "multimodal/final_proposed_7mod.pt").strip()
        or "multimodal/final_proposed_7mod.pt",
        artifacts_dir=os.environ.get("MAMMOSENSE_ARTIFACTS_DIR", "backend/artifacts").strip()
        or "backend/artifacts",
        mc_passes=_parse_int(("MAMMOSENSE_MC_PASSES",), 20, minimum=2),
        max_image_bytes=_parse_int(("MAMMOSENSE_MAX_IMAGE_BYTES",), 26_214_400, minimum=1024),
        max_tabular_bytes=_parse_int(("MAMMOSENSE_MAX_TABULAR_BYTES",), 2_097_152, minimum=64),
        rate_limit_per_minute=_parse_int(
            ("MAMMOSENSE_RATE_LIMIT_PER_MIN",),
            0 if detected_env == "testing" else 360,
            minimum=0,
        ),
        gzip_minimum_size=_parse_int(("MAMMOSENSE_GZIP_MIN_BYTES",), 1024, minimum=256),
    )
