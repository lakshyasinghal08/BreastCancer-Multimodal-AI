"""System health, database connectivity & production monitoring endpoints."""

from __future__ import annotations

import os
import sqlite3
import subprocess
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends

from src.utils.paths import get_project_root

from ...core.config import get_settings
from ...database.session import get_db
from ...schemas import HealthResponse, SystemStatusResponse
from ...services.inference_service import CDSSInferenceService
from ..deps import get_cdss_service

router = APIRouter(tags=["System"])

_SERVER_STARTED_AT = datetime.now(timezone.utc).isoformat()


@lru_cache(maxsize=1)
def _resolve_git_commit() -> Optional[str]:
    for env_key in ("RENDER_GIT_COMMIT", "VERCEL_GIT_COMMIT_SHA", "GIT_COMMIT", "SOURCE_VERSION"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val[:12]
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(get_project_root()),
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()[:12]
    except Exception:
        pass
    return None


def _read_process_memory_mb() -> Optional[float]:
    """Read current process RSS memory safely across Linux/Windows without extra required deps."""
    try:
        import psutil  # type: ignore

        rss = psutil.Process(os.getpid()).memory_info().rss
        return round(rss / (1024 * 1024), 2)
    except Exception:
        pass

    proc_status = Path("/proc/self/status")
    if proc_status.is_file():
        try:
            for line in proc_status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    kb = float(line.split()[1])
                    return round(kb / 1024.0, 2)
        except Exception:
            pass
    return None


@router.get("/health", response_model=HealthResponse)
def health(
    service: CDSSInferenceService = Depends(get_cdss_service),
    db: sqlite3.Connection = Depends(get_db),
) -> HealthResponse:
    """Return active model identity, device, parameter counts, and live database connectivity."""
    db_status = "connected"
    try:
        db.execute("SELECT 1").fetchone()
    except Exception:
        db_status = "error"
    res = service.get_health()
    return res.model_copy(update={"database_status": db_status})


@router.get("/system/status", response_model=SystemStatusResponse)
def system_status(
    service: CDSSInferenceService = Depends(get_cdss_service),
    db: sqlite3.Connection = Depends(get_db),
) -> SystemStatusResponse:
    """Return comprehensive production monitoring telemetry for Admin/System Status views."""
    settings = get_settings()
    db_status = "connected"
    try:
        db.execute("SELECT 1").fetchone()
    except Exception:
        db_status = "error"

    h = service.get_health()
    db_backend = "postgresql" if settings.database_url.startswith(("postgres://", "postgresql://")) else "sqlite"
    build_time = (
        os.environ.get("MAMMOSENSE_BUILD_TIME")
        or os.environ.get("BUILD_TIME")
        or _SERVER_STARTED_AT
    )
    model_ready = bool(getattr(service, "model_ready", h.status == "ok"))
    engine_status = "ready" if model_ready else "unavailable"
    if db_status != "connected" or not model_ready:
        api_state = "degraded"
    else:
        api_state = "healthy"

    return SystemStatusResponse(
        deployment_version=settings.app_version,
        environment=settings.env,
        git_commit=_resolve_git_commit(),
        build_time=build_time,
        server_started_at=_SERVER_STARTED_AT,
        server_time_utc=datetime.now(timezone.utc).isoformat(),
        model_version=h.loaded_model,
        backend_status="ok" if model_ready else "degraded",
        database_status=db_status,
        database_backend=db_backend,
        api_status=api_state,
        inference_engine_status=engine_status,
        device=h.device,
        active_parameters=h.active_parameters,
        detached_pipeline_parameters=h.detached_pipeline_parameters,
        memory_rss_mb=_read_process_memory_mb(),
        gse45827_excluded=h.gse45827_excluded,
        datasets_mode="local_datasets" if getattr(service, "_datasets_available", False) else "cloud_runtime_artifacts",
    )
