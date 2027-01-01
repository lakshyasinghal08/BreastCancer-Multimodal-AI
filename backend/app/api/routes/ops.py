"""Operations, Observability Logs, Monitoring Metrics, Admin & MLOps Registry endpoints."""

from __future__ import annotations

import sqlite3
from typing import Optional

from fastapi import APIRouter, Depends, Query
from fastapi.responses import Response

from ...auth import require_roles
from ...database.session import get_db
from ...schemas.operations import (
    AdminOverviewResponse,
    ApiVersionInfo,
    AuditLogsResponse,
    MLOpsRegistryResponse,
    MLOpsSwitchPreviewRequest,
    MLOpsSwitchPreviewResponse,
    MonitoringMetricsResponse,
)
from ...services.inference_service import CDSSInferenceService
from ...services.mlops_service import MLOpsService
from ...services.observability_service import ObservabilityService
from ..deps import get_cdss_service

router = APIRouter(tags=["Operations, MLOps & Governance"])


def _get_mlops_service(service: CDSSInferenceService = Depends(get_cdss_service)) -> MLOpsService:
    return MLOpsService(service)


@router.get("/logs", response_model=AuditLogsResponse)
def get_admin_logs(
    level: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
    _admin=Depends(require_roles("admin", "org_admin", "super_admin")),
    db: sqlite3.Connection = Depends(get_db),
) -> AuditLogsResponse:
    """Admin-only structured HTTP, inference & security audit log stream."""
    return ObservabilityService.get_audit_logs(db, level=level, search=search, limit=limit)


@router.get("/monitoring/metrics", response_model=MonitoringMetricsResponse)
def get_monitoring_metrics(
    _user=Depends(require_roles("doctor", "radiologist", "researcher", "nurse", "admin", "org_admin", "super_admin")),
    db: sqlite3.Connection = Depends(get_db),
) -> MonitoringMetricsResponse:
    """Return real usage metrics, latency, success/failure rates, and prediction distributions."""
    return ObservabilityService.get_monitoring_metrics(db)


@router.get("/admin/overview", response_model=AdminOverviewResponse)
def get_admin_overview(
    _admin=Depends(require_roles("admin", "org_admin", "super_admin")),
    service: CDSSInferenceService = Depends(get_cdss_service),
    db: sqlite3.Connection = Depends(get_db),
) -> AdminOverviewResponse:
    """Admin-only governance overview aggregating users, roles, cases, reports & platform health."""
    return ObservabilityService.get_admin_overview(db, model_ready=bool(getattr(service, "model_ready", False)))


@router.get("/admin/export")
def export_admin_statistics(
    _admin=Depends(require_roles("admin", "org_admin", "super_admin")),
    db: sqlite3.Connection = Depends(get_db),
) -> Response:
    """Admin-only CSV export of persisted operational summaries (no patient images/passwords)."""
    csv_body = ObservabilityService.export_admin_csv(db)
    return Response(
        content=csv_body,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="mammosense_admin_statistics.csv"'},
    )


@router.get("/mlops/registry", response_model=MLOpsRegistryResponse)
def get_mlops_registry(
    mlops: MLOpsService = Depends(_get_mlops_service),
) -> MLOpsRegistryResponse:
    """Return verified MLOps checkpoint inventory with SHA-256 checksums, input shapes & latencies."""
    return mlops.get_registry()


@router.post("/mlops/switch-preview", response_model=MLOpsSwitchPreviewResponse)
def preview_model_switch(
    payload: MLOpsSwitchPreviewRequest,
    _admin=Depends(require_roles("admin", "org_admin", "super_admin")),
    mlops: MLOpsService = Depends(_get_mlops_service),
) -> MLOpsSwitchPreviewResponse:
    """Admin-only validation preview for blue/green model checkpoint promotion (zero live weight mutation)."""
    return mlops.preview_switch_target(payload.target_model_id)


@router.get("/version", response_model=ApiVersionInfo)
@router.get("/capabilities", response_model=ApiVersionInfo)
def get_api_version_info() -> ApiVersionInfo:
    """Discover API versioning support (/api/v1 and forward-ready /api/v2)."""
    return ApiVersionInfo(
        service="MammoSense CDSS API",
        active_api_version="v1",
        supported_versions=["v1", "v2"],
        legacy_root_routes_active=True,
        v1_prefix="/api/v1",
        v2_prefix="/api/v2",
        capabilities={
            "v1": [
                "auth",
                "patients",
                "cases",
                "reports",
                "predict",
                "explainability",
                "demo",
                "assistant",
                "research",
                "mlops",
                "monitoring",
                "admin",
            ],
            "v2": [
                "counterfactuals",
                "what-if-simulation",
                "research-validation-curves",
                "dataset-explorer",
                "mlops-sha256-registry",
                "structured-trace-errors",
            ],
        },
    )
