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
from fastapi.responses import JSONResponse

from src.utils.paths import get_project_root

from ...core.config import get_settings
from ...core.startup import run_startup_validation
from ...database.session import get_db
from ...schemas import HealthResponse, ReadinessResponse, RootResponse, SystemStatusResponse
from ...services.inference_service import CDSSInferenceService
from ...services.observability_service import (
    get_live_latency_stats,
    get_queue_depth,
    read_cpu_usage_pct,
    read_storage_stats_gb,
)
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


@router.get("/", response_model=RootResponse)
def root() -> RootResponse:
    """Return service discovery metadata at the API root without interfering with application routes."""
    settings = get_settings()
    return RootResponse(
        service="MammoSense API",
        status="online",
        version=settings.app_version,
        environment=settings.env,
        docs="/docs",
        openapi="/openapi.json",
        health="/health",
        ready="/ready",
    )


@router.get("/health", response_model=HealthResponse)
def health(
    service: CDSSInferenceService = Depends(get_cdss_service),
    db: sqlite3.Connection = Depends(get_db),
) -> HealthResponse:
    """Return active model identity, connectivity, runtime metadata, and inference readiness."""
    settings = get_settings()
    db_status = "connected"
    try:
        db.execute("SELECT 1").fetchone()
    except Exception:
        db_status = "error"
    res = service.get_health()
    model_ready = bool(getattr(service, "model_ready", res.status == "ok"))
    inference_state = "ready" if model_ready else "unavailable"
    overall_status = "ok" if (model_ready and db_status == "connected") else "degraded"
    return res.model_copy(
        update={
            "status": overall_status,
            "service": "MammoSense API",
            "environment": settings.env,
            "version": settings.app_version,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "database": db_status,
            "database_status": db_status,
            "inference": inference_state,
        }
    )


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    responses={503: {"model": ReadinessResponse}},
)
def ready(
    service: CDSSInferenceService = Depends(get_cdss_service),
    db: sqlite3.Connection = Depends(get_db),
) -> ReadinessResponse | JSONResponse:
    """Verify runtime artifacts, inference initialization, database, and required checkpoints."""
    settings = get_settings()
    db_ok = True
    try:
        db.execute("SELECT 1").fetchone()
    except Exception:
        db_ok = False

    diag = run_startup_validation(emit_logs=False)
    model_ready = bool(getattr(service, "model_ready", False)) and getattr(service, "fusion_model", None) is not None
    encoders_ready = all(
        getattr(service, attr, None) is not None
        for attr in ("clin_encoder", "ehr_brca_encoder", "ehr_tcga_encoder", "rna_scaler")
    )
    checkpoints_ok = len(diag.missing_checkpoints) == 0
    artifacts_ok = len(diag.missing_artifacts) == 0
    benchmarks_ok = len(diag.missing_benchmarks) == 0

    is_ready = bool(
        db_ok and model_ready and encoders_ready and diag.ready and checkpoints_ok and artifacts_ok and benchmarks_ok
    )
    missing_resources = list(
        dict.fromkeys([*diag.missing_checkpoints, *diag.missing_artifacts, *diag.missing_benchmarks])
    )
    payload = ReadinessResponse(
        status="ready" if is_ready else "not_ready",
        ready=is_ready,
        service="MammoSense API",
        environment=settings.env,
        version=settings.app_version,
        timestamp=datetime.now(timezone.utc).isoformat(),
        checks={
            "inference_service": "ready" if (model_ready and encoders_ready) else "unavailable",
            "database": "connected" if db_ok else "error",
            "checkpoints": "ok" if checkpoints_ok else "missing",
            "runtime_artifacts": "ok" if artifacts_ok else "missing",
            "benchmarks": "ok" if benchmarks_ok else "missing",
        },
        missing_resources=missing_resources,
    )
    if not is_ready:
        return JSONResponse(status_code=503, content=payload.model_dump())
    return payload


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

    storage_total, storage_used, storage_free = read_storage_stats_gb()
    avg_resp, p95_resp = get_live_latency_stats()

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
        database_version="PostgreSQL" if db_backend == "postgresql" else f"SQLite {sqlite3.sqlite_version} WAL",
        api_status=api_state,
        inference_engine_status=engine_status,
        device=h.device,
        active_parameters=h.active_parameters,
        detached_pipeline_parameters=h.detached_pipeline_parameters,
        memory_rss_mb=_read_process_memory_mb(),
        cpu_usage_pct=read_cpu_usage_pct(),
        storage_total_gb=storage_total,
        storage_used_gb=storage_used,
        storage_free_gb=storage_free,
        avg_response_ms=avg_resp,
        p95_response_ms=p95_resp,
        queue_depth=get_queue_depth(),
        cache_status=f"active (curves/demo/benchmarks cached; in-flight={get_queue_depth()})",
        last_restart=_SERVER_STARTED_AT,
        frontend_expected_version="1.0.0",
        gse45827_excluded=h.gse45827_excluded,
        datasets_mode="local_datasets" if getattr(service, "_datasets_available", False) else "cloud_runtime_artifacts",
    )
