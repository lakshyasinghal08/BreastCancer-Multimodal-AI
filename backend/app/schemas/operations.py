"""Pydantic schemas for Phase 10 Production Monitoring, Observability, Admin, MLOps & API Versioning."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class AuditLogItem(BaseModel):
    id: str
    event_type: str
    request_id: Optional[str] = None
    user_id: Optional[str] = None
    endpoint: str
    method: str
    status_code: int
    latency_ms: float
    model_time_ms: Optional[float] = None
    level: str
    message: str
    detail_json: Optional[Dict[str, Any]] = None
    created_at: str


class AuditLogsResponse(BaseModel):
    total_logs: int
    filtered_count: int
    error_count: int
    warning_count: int
    logs: List[AuditLogItem] = Field(default_factory=list)


class UsageBucket(BaseModel):
    label: str
    requests: int
    predictions: int
    errors: int


class DistributionBucket(BaseModel):
    label: str
    count: int
    pct: float


class MonitoringMetricsResponse(BaseModel):
    generated_at: str
    total_requests: int
    total_predictions: int
    persisted_reports_count: int
    average_latency_ms: float
    p95_latency_ms: float
    average_model_time_ms: Optional[float] = None
    average_confidence: Optional[float] = None
    success_rate_pct: float
    failure_rate_pct: float
    queue_depth: int
    daily_usage: List[UsageBucket] = Field(default_factory=list)
    weekly_usage: List[UsageBucket] = Field(default_factory=list)
    monthly_usage: List[UsageBucket] = Field(default_factory=list)
    prediction_distribution: List[DistributionBucket] = Field(default_factory=list)
    case_distribution: List[DistributionBucket] = Field(default_factory=list)
    user_distribution: List[DistributionBucket] = Field(default_factory=list)
    triage_distribution: List[DistributionBucket] = Field(default_factory=list)


class AdminUserSummary(BaseModel):
    id: str
    name: str
    email: str
    role: str
    created_at: str
    case_count: int
    report_count: int


class AdminOverviewResponse(BaseModel):
    generated_at: str
    environment: str
    deployment_version: str
    model_status: str
    api_status: str
    database_status: str
    total_users: int
    total_patients: int
    total_cases: int
    total_reports: int
    total_audit_logs: int
    role_breakdown: Dict[str, int] = Field(default_factory=dict)
    users: List[AdminUserSummary] = Field(default_factory=list)
    recent_reports: List[Dict[str, Any]] = Field(default_factory=list)
    recent_cases: List[Dict[str, Any]] = Field(default_factory=list)


class MLOpsModelSpec(BaseModel):
    model_id: str
    display_name: str
    category: str
    version: str
    is_active: bool
    framework: str
    checkpoint_path: str
    sha256_hash: str
    saved_at_utc: str
    dataset_version: str
    input_shape: str
    output_classes: List[str] = Field(default_factory=list)
    parameter_count: Optional[int] = None
    memory_mb: float
    cpu_mean_latency_ms: Optional[float] = None
    evaluated_auc: Optional[str] = None
    switch_supported: bool = False


class MLOpsRegistryResponse(BaseModel):
    generated_at: str
    active_model_id: str
    active_model_name: str
    framework_version: str
    device: str
    dataset_version: str
    models: List[MLOpsModelSpec] = Field(default_factory=list)
    switching_architecture_note: str


class MLOpsSwitchPreviewRequest(BaseModel):
    target_model_id: str = Field(..., min_length=2, max_length=64)


class MLOpsSwitchPreviewResponse(BaseModel):
    current_active_model: str
    requested_model_id: str
    valid_target: bool
    live_hot_swap_enabled: bool
    message: str
    target_spec: MLOpsModelSpec


class ApiVersionInfo(BaseModel):
    service: str
    active_api_version: str
    supported_versions: List[str] = Field(default_factory=list)
    legacy_root_routes_active: bool = True
    v1_prefix: str = "/api/v1"
    v2_prefix: str = "/api/v2"
    capabilities: Dict[str, List[str]] = Field(default_factory=dict)
