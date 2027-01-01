"""Pydantic schemas for MammoSense Phase 8 Research Validation & Dataset Explorer APIs."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class CurvePoint(BaseModel):
    x: float
    y: float
    threshold: Optional[float] = None


class ConfusionMatrixMetrics(BaseModel):
    threshold: float
    tp: int
    fp: int
    tn: int
    fn: int
    accuracy: float
    precision: float
    recall_sensitivity: float
    specificity: float
    f1_score: float


class ModelCurveBundle(BaseModel):
    model_id: str
    display_name: str
    track: str
    cohort: str
    evaluation_protocol: str
    n_samples: int
    roc_auc: float
    average_precision: float
    roc_points: List[CurvePoint] = Field(default_factory=list)
    pr_points: List[CurvePoint] = Field(default_factory=list)
    confusion_matrices: List[ConfusionMatrixMetrics] = Field(default_factory=list)


class CalibrationBin(BaseModel):
    bin_label: str
    bin_lower: float
    bin_upper: float
    mean_predicted_prob: Optional[float] = None
    empirical_positive_rate: Optional[float] = None
    count: int


class ConfidenceHistogramBin(BaseModel):
    bin_label: str
    raw_count: int
    calibrated_count: int


class CalibrationSummaryRow(BaseModel):
    state: str
    ece: float
    mce: float
    ace: float
    brier_score: float
    nll: float
    mc_passes: int
    mean_mc_std: float
    mean_mutual_info: float


class TriageTierRow(BaseModel):
    triage_tier: str
    patient_count: int
    pct_of_cohort: float
    calibrated_accuracy: float
    mean_mc_std: float
    mean_entropy: float


class UncertaintyHistogramBin(BaseModel):
    bin_label: str
    count: int
    correct_count: int
    incorrect_count: int


class FaithfulnessRow(BaseModel):
    perturbation: str
    n_eligible: int
    mean_abs_delta_p: float
    std_abs_delta_p: float
    median_abs_delta_p: float
    decision_flip_rate_pct: float
    faithful_gating_verified: bool


class AttentionWeightSummaryRow(BaseModel):
    modality: str
    mean_weight_when_present: Optional[float] = None
    sd_weight_when_present: Optional[float] = None
    median_weight_when_present: Optional[float] = None
    n_present: int
    max_weight_when_absent: Optional[float] = None
    n_absent: int
    strict_zero_verified: bool


class StatisticalValidationRow(BaseModel):
    comparison: str
    n_paired: int
    proposed_roc_auc: float
    proposed_auc_95ci: str
    proposed_f1_95ci: str
    proposed_acc_95ci: str
    comparator_roc_auc: float
    delta_auc: float
    delong_z: float
    delong_p_value: float
    mcnemar_chi2: float
    mcnemar_p_value: float
    proposed_wins_comparator_losses: int
    comparator_wins_proposed_losses: int


class TimelinePhaseItem(BaseModel):
    phase: str
    title: str
    status: str
    summary: str
    verified_metric: str
    artifact_source: str


class PublicationEvidenceItem(BaseModel):
    gap_id: str
    research_gap: str
    proposed_solution: str
    experiment_name: str
    verified_evidence: str
    limitation_or_honesty_note: str


class ResearchOverviewKPIs(BaseModel):
    proposed_model_name: str
    evaluation_protocol: str
    cohort_size: int
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall_sensitivity: float
    specificity: float
    f1_score: float
    roc_auc: float
    roc_auc_95ci: str
    pr_auc: float
    brier_score_raw: float
    brier_score_calibrated: float
    ece_raw: float
    ece_calibrated: float
    ece_reduction_pct: float
    concat_baseline_auc: float
    auc_delta_vs_concat: float
    f1_delta_vs_concat: float
    detached_core_params_m: float
    detached_core_weight_mb: float
    cpu_mean_ms: float
    cpu_p95_ms: float
    gpu_latency_status: str


class ResearchMetricsResponse(BaseModel):
    source_dir: str
    selected_threshold: float
    overview: ResearchOverviewKPIs
    curve_models: List[ModelCurveBundle] = Field(default_factory=list)
    calibration_summary: List[CalibrationSummaryRow] = Field(default_factory=list)
    calibration_raw_bins: List[CalibrationBin] = Field(default_factory=list)
    calibration_calibrated_bins: List[CalibrationBin] = Field(default_factory=list)
    confidence_histogram: List[ConfidenceHistogramBin] = Field(default_factory=list)
    triage_tiers: List[TriageTierRow] = Field(default_factory=list)
    uncertainty_histogram: List[UncertaintyHistogramBin] = Field(default_factory=list)
    faithfulness_ablation: List[FaithfulnessRow] = Field(default_factory=list)
    attention_weights: List[AttentionWeightSummaryRow] = Field(default_factory=list)
    statistical_validation: List[StatisticalValidationRow] = Field(default_factory=list)
    experiment_timeline: List[TimelinePhaseItem] = Field(default_factory=list)
    publication_evidence: List[PublicationEvidenceItem] = Field(default_factory=list)


class MultimodalComparisonRow(BaseModel):
    arch: str
    model: str
    rna_representation: str
    rna_in_features: int
    cv_roc_auc_mean: float
    cv_roc_auc_sd: float
    cv_f1_mean: float
    cv_f1_sd: float
    cv_acc_mean: float
    cv_acc_sd: float
    oof_roc_auc: float
    oof_roc_auc_95ci: str
    oof_pr_auc: float
    oof_accuracy: float
    oof_f1: float
    oof_ece_raw: float
    oof_ece_temp_scaled: float
    oof_brier_raw: float
    oof_brier_temp_scaled: float
    total_parameters: int
    weight_memory_mb: float


class UnimodalBenchmarkRow(BaseModel):
    track: str
    model_id: str
    display_name: str
    cohort: str
    n_eval: int
    evaluation_protocol: str
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall_sensitivity: float
    specificity: float
    f1_score: float
    roc_auc: float
    pr_auc: float
    brier_score: float
    ece: float
    total_parameters: int
    weight_memory_mb: float
    cv_roc_auc_mean_sd: Optional[str] = None


class EfficiencyBenchmarkRow(BaseModel):
    family: str
    component: str
    total_parameters: int
    params_m: float
    weight_mb: float
    total_macs: Optional[int] = None
    mflops: Optional[float] = None
    gflops: Optional[float] = None
    cpu_mean_ms: float
    cpu_p95_ms: float
    gpu_latency_ms: str


class ResearchComparisonResponse(BaseModel):
    multimodal_models: List[MultimodalComparisonRow] = Field(default_factory=list)
    unimodal_models: List[UnimodalBenchmarkRow] = Field(default_factory=list)
    efficiency_benchmarks: List[EfficiencyBenchmarkRow] = Field(default_factory=list)
    highlights: Dict[str, str] = Field(default_factory=dict)


class UltrasoundNoiseRow(BaseModel):
    noise_type: str
    severity: str
    sigma_or_prob: float
    n_eval: int
    accuracy: float
    f1_score: float
    roc_auc: float
    auc_retention_pct: float


class CalibrationAblationDelta(BaseModel):
    ece_raw: float
    ece_calibrated: float
    ece_reduction_pct: float
    brier_raw: float
    brier_calibrated: float
    brier_reduction_pct: float
    nll_raw: float
    nll_calibrated: float
    nll_reduction_pct: float


class ResearchAblationResponse(BaseModel):
    rna_pca16_ablation: List[MultimodalComparisonRow] = Field(default_factory=list)
    fusion_strategy_ablation: List[MultimodalComparisonRow] = Field(default_factory=list)
    xai_faithfulness_ablation: List[FaithfulnessRow] = Field(default_factory=list)
    calibration_ablation: CalibrationAblationDelta
    ultrasound_noise_ablation: List[UltrasoundNoiseRow] = Field(default_factory=list)


class MissingModalityRow(BaseModel):
    experiment_group: str
    model_id: str
    model_label: str
    scenario: str
    scenario_label: str
    n_eligible: int
    roc_auc: float
    pr_auc: float
    accuracy: float
    f1_score: float
    brier_score: float
    ece: float
    auc_retention_pct: float
    f1_retention_pct: float


class MissingModalityResponse(BaseModel):
    single_drop: List[MissingModalityRow] = Field(default_factory=list)
    multi_missing: List[MissingModalityRow] = Field(default_factory=list)
    summary: Dict[str, str] = Field(default_factory=dict)


class ModalityDatasetSummary(BaseModel):
    modality_key: str
    display_name: str
    task_type: str
    unique_patients: int
    readable_samples: int
    train_patients: int
    val_patients: int
    test_patients: int
    pct_of_patients: float


class PairingCardinalityRow(BaseModel):
    modality_cardinality_k: int
    label: str
    cohort: str
    patient_count: int
    train_count: int
    val_count: int
    test_count: int
    pct_of_cohort: float


class CohortClassDistributionRow(BaseModel):
    cohort_name: str
    task_type: str
    positive_label: str
    negative_label: str
    total_evaluated: int
    positive_count: int
    negative_count: int
    positive_rate_pct: float


class DatasetExplorerResponse(BaseModel):
    total_unique_clean_patients: int
    total_readable_samples: int
    excluded_records_count: int
    raw_numeric_collisions_prevented: List[str] = Field(default_factory=list)
    split_overlaps: Dict[str, int] = Field(default_factory=dict)
    split_patients: Dict[str, int] = Field(default_factory=dict)
    tcga_5fold_patients: Dict[str, int] = Field(default_factory=dict)
    modality_breakdown: List[ModalityDatasetSummary] = Field(default_factory=list)
    pairing_cardinality: List[PairingCardinalityRow] = Field(default_factory=list)
    class_distributions: List[CohortClassDistributionRow] = Field(default_factory=list)
    privacy_notice: str
