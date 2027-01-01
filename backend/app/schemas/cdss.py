"""Typed Pydantic schemas for MammoSense CDSS FastAPI endpoints."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    detail: Any
    error_code: str
    status_code: int
    path: str
    request_id: Optional[str] = None
    timestamp: str


class RootResponse(BaseModel):
    service: str = Field("MammoSense API", description="Public API service name.")
    status: str = Field("online", description="Service reachability status.")
    version: str = Field(..., description="Deployed backend version.")
    environment: str = Field(..., description="Runtime environment mode.")
    docs: str = Field("/docs", description="Swagger UI endpoint path.")
    openapi: str = Field("/openapi.json", description="OpenAPI schema endpoint path.")
    health: str = Field("/health", description="Health endpoint path.")
    ready: str = Field("/ready", description="Readiness endpoint path.")


class ReadinessResponse(BaseModel):
    status: str = Field(..., description="Readiness status ('ready' or 'not_ready').")
    ready: bool = Field(..., description="True when inference engine, DB, and artifacts are ready.")
    service: str = Field("MammoSense API", description="Public API service name.")
    environment: str = Field(..., description="Runtime environment mode.")
    version: str = Field(..., description="Deployed backend version.")
    timestamp: str = Field(..., description="ISO-8601 UTC check timestamp.")
    checks: Dict[str, str] = Field(default_factory=dict, description="Component-level readiness map.")
    missing_resources: List[str] = Field(default_factory=list, description="Any missing required assets.")


class SplitVerificationSummary(BaseModel):
    train_patients: int
    val_patients: int
    test_patients: int
    tcga_paired_patients: int
    tcga_cv_folds: int
    zero_leakage_verified: bool


class HealthResponse(BaseModel):
    status: str = Field(..., description="API health status ('ok' or 'degraded').")
    service: str = Field("MammoSense API", description="Public API service name.")
    environment: str = Field("development", description="Runtime environment mode.")
    version: str = Field("1.1.0", description="Deployed backend version.")
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO-8601 UTC health check timestamp.",
    )
    loaded_model: str = Field(..., description="Loaded multimodal checkpoint architecture & file name.")
    checkpoint_path: str = Field(..., description="Relative path to active multimodal checkpoint.")
    checkpoint_timestamp: str = Field(..., description="ISO-8601 UTC timestamp of checkpoint modification.")
    device: str = Field(..., description="Active PyTorch runtime device ('cpu' or 'cuda').")
    active_parameters: int = Field(..., description="Parameters in the detached 7-modality fusion core.")
    active_params_m: float = Field(..., description="Fusion core parameter count in millions.")
    detached_pipeline_parameters: int = Field(..., description="Parameters including detached image/clinical extractors.")
    detached_pipeline_params_m: float = Field(..., description="Detached full pipeline parameter count in millions.")
    core_weight_mb: Optional[float] = Field(None, description="Weight size (MB) of final_proposed_7mod.pt core.")
    core_macs: Optional[int] = Field(None, description="Multiply-Accumulate operations per forward pass.")
    core_mflops: Optional[float] = Field(None, description="MFLOPs of fusion core.")
    core_gflops: Optional[float] = Field(None, description="GFLOPs of fusion core.")
    cpu_mean_ms: Optional[float] = Field(None, description="Profiled CPU mean latency (ms).")
    cpu_p95_ms: Optional[float] = Field(None, description="Profiled CPU p95 latency (ms).")
    gse45827_excluded: bool = Field(..., description="Confirms 14.11M GSE45827 encoder is excluded from runtime fusion.")
    split_verification: Optional[SplitVerificationSummary] = None
    supported_tasks: List[str] = Field(default_factory=list)
    database_status: str = Field("connected", description="Live SQLite database connection status.")
    database: str = Field("connected", description="Live database connectivity state.")
    inference: str = Field("ready", description="Inference engine readiness state.")


class ModelEntry(BaseModel):
    category: str
    model_id: str
    display_name: str
    cohort: Optional[str] = None
    checkpoint_path: str
    file_size_bytes: int
    file_size_mb: float
    modified_at: str
    parameters: Optional[int] = None
    metrics: Dict[str, Any] = Field(default_factory=dict)


class ModelsResponse(BaseModel):
    total_models: int
    models: List[ModelEntry]


class BenchmarksResponse(BaseModel):
    master_results_table: List[Dict[str, Any]]
    missing_modality_ablations: List[Dict[str, Any]]
    busi_ultrasound_noise: List[Dict[str, Any]]
    efficiency_profiling: List[Dict[str, Any]]
    calibration_uncertainty_summary: List[Dict[str, Any]]
    faithfulness_ablation: List[Dict[str, Any]]
    statistical_validation: List[Dict[str, Any]]


class ModalityBreakdownItem(BaseModel):
    slot_index: int
    modality_key: str
    display_name: str
    mask_value: int = Field(..., ge=0, le=1)
    present: bool
    attention_weight: float
    influence_pct: float
    plain_status: str
    source_type: str


class GradCAMOverlay(BaseModel):
    modality_key: str
    display_name: str
    target_class_index: int
    predicted_modality_prob: float
    gradcam_overlay_base64: str
    gradcam_pp_overlay_base64: str
    original_image_base64: str


class FeatureAttribution(BaseModel):
    feature_name: str
    feature_value: float
    shap_value: float
    abs_shap_value: float


class TabularAttributionBundle(BaseModel):
    modality_key: str
    display_name: str
    top_features: List[FeatureAttribution]


class PredictResponse(BaseModel):
    task_type: str
    predicted_class: str
    predicted_label: int
    raw_logits: List[float]
    raw_probability: float
    calibrated_probability: float
    temperature_used: float
    mc_mean_probability: float
    mc_std: float
    mc_variance: float
    predictive_entropy: float
    mutual_information: float
    mc_passes: int
    agreement_pct: float
    confidence_level: str
    confidence_headline: str
    triage_tier: str
    triage_code: str
    triage_action_headline: str
    triage_risk_band: str
    triage_rationale: str
    recommended_next_step: str
    active_modality_count: int
    availability_mask: List[int]
    modality_breakdown: List[ModalityBreakdownItem]
    gradcam_overlays: List[GradCAMOverlay]
    tabular_attributions: List[TabularAttributionBundle]
    inference_latency_ms: float
    disclaimer: str
    model_version: str = "Unified7ModalityFusionNet (final_proposed_7mod.pt)"
    missing_modalities: List[str] = Field(default_factory=list)
    case_id: Optional[str] = None
    report_id: Optional[str] = None


class PresetFileDescriptor(BaseModel):
    modality_key: str
    filename: str
    content_type: str
    base64_data: str


class PresetCaseResponse(BaseModel):
    preset_id: str
    title: str
    description: str
    patient_id: str
    task_type: str
    ground_truth_label: str
    images: List[PresetFileDescriptor] = Field(default_factory=list)
    clinical_data: Optional[Dict[str, float]] = None
    ehr_data: Optional[Dict[str, Any]] = None
    rna_cnv_data: Optional[Dict[str, float]] = None


class DemoPatientSummary(BaseModel):
    demo_patient_id: str
    display_name: str
    age_years: int
    gender: str = "Female"
    clinical_profile: str
    clinical_notes: str = ""
    synthetic_note: str
    safety_label: str = "Synthetic Demo Data - Not For Clinical Use"


class DemoCaseListItem(BaseModel):
    demo_case_id: str
    patient_tag: str
    title: str
    subtitle: str
    description: str
    task_type: str
    prediction_type: str = "Clinical Evaluation"
    difficulty: str = "Intermediate"
    clinical_summary: str = ""
    expected_prediction_hint: str = ""
    expected_confidence_hint: str = ""
    is_read_only: bool = True
    patient: DemoPatientSummary
    available_modalities: List[str] = Field(default_factory=list)
    missing_modalities: List[str] = Field(default_factory=list)
    expected_highlights: str
    research_capability: str
    safety_label: str = "Synthetic Demo Data - Not For Clinical Use"


class DemoCasesListResponse(BaseModel):
    safety_banner: str = "Synthetic Demo Data - Not For Clinical Use"
    total_cases: int
    cases: List[DemoCaseListItem]


class DemoCasePayloadResponse(BaseModel):
    demo_case_id: str
    patient_tag: str
    title: str
    subtitle: str
    description: str
    task_type: str
    prediction_type: str = "Clinical Evaluation"
    difficulty: str = "Intermediate"
    clinical_summary: str = ""
    expected_prediction_hint: str = ""
    expected_confidence_hint: str = ""
    is_read_only: bool = True
    ground_truth_label: str
    patient: DemoPatientSummary
    available_modalities: List[str] = Field(default_factory=list)
    missing_modalities: List[str] = Field(default_factory=list)
    research_capability: str
    images: List[PresetFileDescriptor] = Field(default_factory=list)
    clinical_data: Optional[Dict[str, float]] = None
    ehr_data: Optional[Dict[str, Any]] = None
    rna_cnv_data: Optional[Dict[str, float]] = None
    safety_label: str = "Synthetic Demo Data - Not For Clinical Use"
    is_synthetic_demo: bool = True


class DemoRunResponse(BaseModel):
    demo_case: DemoCaseListItem
    result: PredictResponse
    clinical_summary: str
    recommendation: str
    generated_at: str
    is_synthetic_demo: bool = True
    safety_label: str = "Synthetic Demo Data - Not For Clinical Use"


class DemoReportResponse(BaseModel):
    report_id: str
    demo_case_id: str
    demo_patient_id: str
    title: str
    patient: DemoPatientSummary
    task_type: str
    prediction_type: str
    difficulty: str
    prediction: str
    predicted_label: int
    confidence: float
    uncertainty: float
    agreement_pct: float
    triage_tier: str
    triage_code: str
    triage_action_headline: str
    triage_risk_band: str
    triage_rationale: str
    recommended_next_step: str
    clinical_summary: str
    modalities_used: List[str] = Field(default_factory=list)
    missing_modalities: List[str] = Field(default_factory=list)
    model_version: str
    latency_ms: float
    created_at: str
    result: PredictResponse
    safety_label: str = "Synthetic Demo Data - Not For Clinical Use"
    is_synthetic_demo: bool = True


class DemoExplainabilityResponse(BaseModel):
    demo_case_id: str
    demo_patient_id: str
    report_id: str
    title: str
    patient: DemoPatientSummary
    task_type: str
    difficulty: str
    prediction: str
    confidence: float
    uncertainty: float
    agreement_pct: float
    triage_tier: str
    recommended_next_step: str
    model_version: str
    latency_ms: float
    created_at: str
    dominant_modality: Optional[str] = None
    dominant_influence_pct: Optional[float] = None
    human_explanation: str
    missing_modality_explanation: str
    modalities_used: List[str] = Field(default_factory=list)
    missing_modalities: List[str] = Field(default_factory=list)
    modality_breakdown: List[ModalityBreakdownItem] = Field(default_factory=list)
    tabular_attributions: List[TabularAttributionBundle] = Field(default_factory=list)
    gradcam_overlays: List[GradCAMOverlay] = Field(default_factory=list)
    visual_xai_modalities: List[Dict[str, Any]] = Field(default_factory=list)
    safety_label: str = "Synthetic Demo Data - Not For Clinical Use"
    is_synthetic_demo: bool = True


class SystemStatusResponse(BaseModel):
    deployment_version: str
    environment: str
    git_commit: Optional[str] = None
    build_time: Optional[str] = None
    server_started_at: str
    server_time_utc: str
    model_version: str
    backend_status: str
    database_status: str
    database_backend: str
    database_version: str = "SQLite 3 WAL"
    api_status: str
    inference_engine_status: str
    device: str
    active_parameters: int
    detached_pipeline_parameters: int
    memory_rss_mb: Optional[float] = None
    cpu_usage_pct: Optional[float] = None
    storage_total_gb: Optional[float] = None
    storage_used_gb: Optional[float] = None
    storage_free_gb: Optional[float] = None
    avg_response_ms: Optional[float] = None
    p95_response_ms: Optional[float] = None
    queue_depth: int = 0
    cache_status: str = "active"
    last_restart: Optional[str] = None
    frontend_expected_version: str = "1.0.0"
    gse45827_excluded: bool
    datasets_mode: str


class DemoPdfExportRequest(BaseModel):
    demo_case_id: str = Field(..., min_length=1, max_length=64)
    demo_patient_id: str = Field(..., min_length=1, max_length=64)
    demo_case_title: str = Field(..., min_length=1, max_length=200)
    task_type: str = Field(..., min_length=1, max_length=32)
    result: PredictResponse
