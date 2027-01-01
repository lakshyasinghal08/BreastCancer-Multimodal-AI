export type TaskType = "diagnosis" | "t_stage" | "survival";
export type UserRole =
  | "super_admin"
  | "org_admin"
  | "admin"
  | "doctor"
  | "radiologist"
  | "researcher"
  | "nurse"
  | "demo_user"
  | "guest";
export type CaseStatus =
  | "created"
  | "analyzed"
  | "reviewed"
  | "archived"
  | "new"
  | "assigned"
  | "processing"
  | "ai_completed"
  | "under_review"
  | "approved";

export interface SplitVerificationSummary {
  train_patients: number;
  val_patients: number;
  test_patients: number;
  tcga_paired_patients: number;
  tcga_cv_folds: number;
  zero_leakage_verified: boolean;
}

export interface HealthResponse {
  status: string;
  service?: string;
  environment?: string;
  version?: string;
  timestamp?: string;
  loaded_model: string;
  checkpoint_path: string;
  checkpoint_timestamp: string;
  device: string;
  active_parameters: number;
  active_params_m: number;
  detached_pipeline_parameters: number;
  detached_pipeline_params_m: number;
  core_weight_mb: number | null;
  core_macs: number | null;
  core_mflops: number | null;
  core_gflops: number | null;
  cpu_mean_ms: number | null;
  cpu_p95_ms: number | null;
  gse45827_excluded: boolean;
  split_verification: SplitVerificationSummary | null;
  supported_tasks: string[];
  database_status?: string;
  database?: string;
  inference?: string;
}

export interface ModelEntry {
  category: string;
  model_id: string;
  display_name: string;
  cohort: string | null;
  checkpoint_path: string;
  file_size_bytes: number;
  file_size_mb: number;
  modified_at: string;
  parameters: number | null;
  metrics: Record<string, string | number | null>;
}

export interface ModelsResponse {
  total_models: number;
  models: ModelEntry[];
}

export interface BenchmarksResponse {
  master_results_table: Record<string, string | number | null>[];
  missing_modality_ablations: Record<string, string | number | null>[];
  busi_ultrasound_noise: Record<string, string | number | null>[];
  efficiency_profiling: Record<string, string | number | null>[];
  calibration_uncertainty_summary: Record<string, string | number | null>[];
  faithfulness_ablation: Record<string, string | number | null>[];
  statistical_validation: Record<string, string | number | null>[];
}

export interface ModalityBreakdownItem {
  slot_index: number;
  modality_key: string;
  display_name: string;
  mask_value: number;
  present: boolean;
  attention_weight: number;
  influence_pct: number;
  plain_status: string;
  source_type: string;
}

export interface GradCAMOverlay {
  modality_key: string;
  display_name: string;
  target_class_index: number;
  predicted_modality_prob: number;
  gradcam_overlay_base64: string;
  gradcam_pp_overlay_base64: string;
  original_image_base64: string;
}

export interface FeatureAttribution {
  feature_name: string;
  feature_value: number;
  shap_value: number;
  abs_shap_value: number;
}

export interface TabularAttributionBundle {
  modality_key: string;
  display_name: string;
  top_features: FeatureAttribution[];
}

export interface PredictResponse {
  task_type: string;
  predicted_class: string;
  predicted_label: number;
  raw_logits: number[];
  raw_probability: number;
  calibrated_probability: number;
  temperature_used: number;
  mc_mean_probability: number;
  mc_std: number;
  mc_variance: number;
  predictive_entropy: number;
  mutual_information: number;
  mc_passes: number;
  agreement_pct: number;
  confidence_level: string;
  confidence_headline: string;
  triage_tier: string;
  triage_code: string;
  triage_action_headline: string;
  triage_risk_band: string;
  triage_rationale: string;
  recommended_next_step: string;
  active_modality_count: number;
  availability_mask: number[];
  modality_breakdown: ModalityBreakdownItem[];
  gradcam_overlays: GradCAMOverlay[];
  tabular_attributions: TabularAttributionBundle[];
  inference_latency_ms: number;
  disclaimer: string;
  model_version?: string;
  missing_modalities?: string[];
  case_id?: string | null;
  report_id?: string | null;
}

export interface PresetFileDescriptor {
  modality_key: string;
  filename: string;
  content_type: string;
  base64_data: string;
}

export interface PresetCaseResponse {
  preset_id: string;
  title: string;
  description: string;
  patient_id: string;
  task_type: TaskType;
  ground_truth_label: string;
  images: PresetFileDescriptor[];
  clinical_data: Record<string, number> | null;
  ehr_data: Record<string, string | number | null> | null;
  rna_cnv_data: Record<string, number> | null;
}

export interface ApiErrorDetail {
  detail: string;
  error_code?: string;
  status_code?: number;
  request_id?: string | null;
}

export interface AuthUser {
  id: string;
  name: string;
  email: string;
  role: UserRole;
  organization_id?: string;
  organization_name?: string | null;
  department_id?: string | null;
  department_name?: string | null;
  status?: string;
  permissions?: string[];
  created_at: string;
}

export interface AuthTokenResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
  user: AuthUser;
}

export interface RegisterPayload {
  name: string;
  email: string;
  password: string;
  role: UserRole;
  organization_name?: string;
  hospital_code?: string;
}

export interface LoginPayload {
  email: string;
  password: string;
}

export interface CreatePatientPayload {
  patient_identifier: string;
  notes?: string;
}

export interface PatientSummaryResponse {
  id: string;
  patient_identifier: string;
  created_by: string;
  notes?: string | null;
  created_at: string;
  case_count: number;
  latest_case_at?: string | null;
}

export interface CreateCasePayload {
  patient_id?: string;
  patient_identifier?: string;
  task_type: TaskType;
  available_modalities?: string[];
  notes?: string;
}

export interface UpdateCasePayload {
  status?: CaseStatus;
  task_type?: TaskType;
  available_modalities?: string[];
  notes?: string;
}

export interface DiagnosticReportSummary {
  id: string;
  case_id: string;
  user_id: string;
  modalities_used: string[];
  missing_modalities: string[];
  prediction: string;
  predicted_label: number;
  confidence: number;
  uncertainty: number;
  triage_tier: string;
  agreement_pct: number;
  model_version: string;
  latency_ms: number;
  created_at: string;
  task_type?: string | null;
  case_status?: string | null;
  patient_id?: string | null;
  patient_identifier?: string | null;
}

export interface PersistedResultSummary {
  task_type: string;
  predicted_class: string;
  predicted_label: number;
  raw_logits: number[];
  raw_probability: number;
  calibrated_probability: number;
  temperature_used: number;
  mc_mean_probability: number;
  mc_std: number;
  mc_variance: number;
  predictive_entropy: number;
  mutual_information: number;
  mc_passes: number;
  agreement_pct: number;
  confidence_level: string;
  confidence_headline: string;
  triage_tier: string;
  triage_code: string;
  triage_action_headline: string;
  triage_risk_band: string;
  triage_rationale: string;
  recommended_next_step: string;
  active_modality_count: number;
  availability_mask: number[];
  modality_breakdown: ModalityBreakdownItem[];
  tabular_attributions: TabularAttributionBundle[];
  visual_xai_modalities?: Array<{
    modality_key: string;
    display_name: string;
    predicted_modality_prob: number;
    target_class_index: number;
  }>;
  disclaimer: string;
}

export interface DiagnosticReportDetail extends DiagnosticReportSummary {
  result_summary?: PersistedResultSummary | null;
}

export interface WorkspaceSummaryResponse {
  today_utc: string;
  database_status: string;
  model_version: string;
  total_patients: number;
  total_cases: number;
  analyzed_cases: number;
  reviewed_cases: number;
  total_reports: number;
  today_patients: number;
  today_cases: number;
  today_reports: number;
  triage_counts: Record<string, number>;
  prediction_counts: Record<string, number>;
  recent_patients: PatientSummaryResponse[];
  recent_cases: CaseSummaryResponse[];
  recent_reports: DiagnosticReportSummary[];
}

export interface ExplainabilitySummaryResponse {
  report_id: string;
  case_id: string;
  patient_identifier: string;
  task_type: string;
  prediction: string;
  confidence: number;
  uncertainty: number;
  agreement_pct: number;
  triage_tier: string;
  model_version: string;
  latency_ms: number;
  created_at: string;
  dominant_modality?: string | null;
  dominant_influence_pct?: number | null;
  human_explanation: string;
  modalities_used: string[];
  missing_modalities: string[];
  modality_breakdown: ModalityBreakdownItem[];
  tabular_attributions: TabularAttributionBundle[];
  visual_xai_modalities: Array<{
    modality_key: string;
    display_name: string;
    predicted_modality_prob: number;
    target_class_index: number;
  }>;
  result_summary?: PersistedResultSummary | null;
}

export interface WorkspaceSummaryResponse {
  today_utc: string;
  database_status: string;
  model_version: string;
  total_patients: number;
  total_cases: number;
  analyzed_cases: number;
  reviewed_cases: number;
  total_reports: number;
  today_patients: number;
  today_cases: number;
  today_reports: number;
  triage_counts: Record<string, number>;
  prediction_counts: Record<string, number>;
  recent_patients: PatientSummaryResponse[];
  recent_cases: CaseSummaryResponse[];
  recent_reports: DiagnosticReportSummary[];
}

export interface CaseSummaryResponse {
  id: string;
  patient_id: string;
  patient_identifier: string;
  created_by: string;
  organization_id?: string;
  department_id?: string | null;
  assigned_doctor_id?: string | null;
  assigned_radiologist_id?: string | null;
  available_modalities: string[];
  task_type: TaskType;
  status: CaseStatus | string;
  workflow_stage?: string;
  notes?: string | null;
  created_at: string;
  report_count: number;
  latest_report_id?: string | null;
  latest_prediction?: string | null;
  latest_confidence?: number | null;
  latest_triage_tier?: string | null;
}

export interface PatientDetailResponse {
  id: string;
  patient_identifier: string;
  created_by: string;
  organization_id?: string;
  department_id?: string | null;
  assigned_doctor_id?: string | null;
  status?: string;
  notes?: string | null;
  created_at: string;
  cases: CaseSummaryResponse[];
}

export interface CaseDetailResponse {
  id: string;
  patient_id: string;
  patient_identifier: string;
  created_by: string;
  organization_id?: string;
  department_id?: string | null;
  assigned_doctor_id?: string | null;
  assigned_radiologist_id?: string | null;
  available_modalities: string[];
  task_type: TaskType;
  status: CaseStatus | string;
  workflow_stage?: string;
  reviewed_by?: string | null;
  reviewed_at?: string | null;
  approved_by?: string | null;
  approved_at?: string | null;
  notes?: string | null;
  created_at: string;
  reports: DiagnosticReportSummary[];
}

export interface DemoPatientSummary {
  demo_patient_id: string;
  display_name: string;
  age_years: number;
  gender?: string;
  clinical_profile: string;
  clinical_notes?: string;
  synthetic_note: string;
  safety_label: string;
}

export interface DemoCaseListItem {
  demo_case_id: string;
  patient_tag: string;
  title: string;
  subtitle: string;
  description: string;
  task_type: TaskType;
  prediction_type?: string;
  difficulty?: string;
  clinical_summary?: string;
  expected_prediction_hint?: string;
  expected_confidence_hint?: string;
  is_read_only?: boolean;
  patient: DemoPatientSummary;
  available_modalities: string[];
  missing_modalities: string[];
  expected_highlights: string;
  research_capability: string;
  safety_label: string;
}

export interface DemoCasesListResponse {
  safety_banner: string;
  total_cases: number;
  cases: DemoCaseListItem[];
}

export interface DemoCasePayloadResponse {
  demo_case_id: string;
  patient_tag: string;
  title: string;
  subtitle: string;
  description: string;
  task_type: TaskType;
  prediction_type?: string;
  difficulty?: string;
  clinical_summary?: string;
  expected_prediction_hint?: string;
  expected_confidence_hint?: string;
  is_read_only?: boolean;
  ground_truth_label: string;
  patient: DemoPatientSummary;
  available_modalities: string[];
  missing_modalities: string[];
  research_capability: string;
  images: PresetFileDescriptor[];
  clinical_data: Record<string, number> | null;
  ehr_data: Record<string, string | number | null> | null;
  rna_cnv_data: Record<string, number> | null;
  safety_label: string;
  is_synthetic_demo: boolean;
}

export interface DemoRunResponse {
  demo_case: DemoCaseListItem;
  result: PredictResponse;
  clinical_summary: string;
  recommendation: string;
  generated_at: string;
  is_synthetic_demo: boolean;
  safety_label: string;
}

export interface DemoReportResponse {
  report_id: string;
  demo_case_id: string;
  demo_patient_id: string;
  title: string;
  patient: DemoPatientSummary;
  task_type: TaskType;
  prediction_type: string;
  difficulty: string;
  prediction: string;
  predicted_label: number;
  confidence: number;
  uncertainty: number;
  agreement_pct: number;
  triage_tier: string;
  triage_code: string;
  triage_action_headline: string;
  triage_risk_band: string;
  triage_rationale: string;
  recommended_next_step: string;
  clinical_summary: string;
  modalities_used: string[];
  missing_modalities: string[];
  model_version: string;
  latency_ms: number;
  created_at: string;
  result: PredictResponse;
  safety_label: string;
  is_synthetic_demo: boolean;
}

export interface DemoExplainabilityResponse {
  demo_case_id: string;
  demo_patient_id: string;
  report_id: string;
  title: string;
  patient: DemoPatientSummary;
  task_type: TaskType;
  difficulty: string;
  prediction: string;
  confidence: number;
  uncertainty: number;
  agreement_pct: number;
  triage_tier: string;
  recommended_next_step: string;
  model_version: string;
  latency_ms: number;
  created_at: string;
  dominant_modality?: string | null;
  dominant_influence_pct?: number | null;
  human_explanation: string;
  missing_modality_explanation: string;
  modalities_used: string[];
  missing_modalities: string[];
  modality_breakdown: ModalityBreakdownItem[];
  tabular_attributions: TabularAttributionBundle[];
  gradcam_overlays: GradCAMOverlay[];
  visual_xai_modalities: Array<{
    modality_key: string;
    display_name: string;
    predicted_modality_prob: number;
    target_class_index: number;
  }>;
  safety_label: string;
  is_synthetic_demo: boolean;
}

export interface SystemStatusResponse {
  deployment_version: string;
  environment: string;
  git_commit?: string | null;
  build_time?: string | null;
  server_started_at: string;
  server_time_utc: string;
  model_version: string;
  backend_status: string;
  database_status: string;
  database_backend: string;
  database_version?: string;
  api_status: string;
  inference_engine_status: string;
  device: string;
  active_parameters: number;
  detached_pipeline_parameters: number;
  memory_rss_mb?: number | null;
  cpu_usage_pct?: number | null;
  storage_total_gb?: number | null;
  storage_used_gb?: number | null;
  storage_free_gb?: number | null;
  avg_response_ms?: number | null;
  p95_response_ms?: number | null;
  queue_depth?: number;
  cache_status?: string;
  last_restart?: string | null;
  frontend_expected_version?: string;
  gse45827_excluded: boolean;
  datasets_mode: string;
}

export interface DemoSessionState {
  demoCase: DemoCasePayloadResponse;
  result: PredictResponse;
  generatedAt: string;
}

export interface AssistantPredictionSummary {
  report_id: string;
  patient_identifier: string;
  task_type: string;
  prediction: string;
  predicted_label: number;
  confidence: number;
  confidence_pct: number;
  risk_level: string;
  triage_tier: string;
  triage_code: string;
  triage_action_headline: string;
}

export interface AssistantReasoningSection {
  patient_profile_summary: string;
  available_information: string[];
  missing_information_list: string[];
  prediction_interpretation: string;
  confidence_interpretation: string;
  main_contributing_factors: string[];
  risk_level: string;
  suggested_review_points: string[];
  counter_evidence_title: string;
  counter_evidence_explanation: string;
}

export interface AssistantContributingFactor {
  modality_key: string;
  display_name: string;
  attention_weight: number;
  influence_pct: number;
  role_summary: string;
  key_drivers: string[];
}

export interface AssistantEvidenceSection {
  dominant_modality?: string | null;
  dominant_influence_pct?: number | null;
  top_contributing_factors: AssistantContributingFactor[];
  top_biomarker_drivers: string[];
  visual_xai_summary: string[];
}

export interface AssistantConfidenceAnalysis {
  ai_confidence_pct: number;
  model_stability: string;
  mc_uncertainty_std: number;
  mc_agreement_pct: number;
  data_completeness_pct: number;
  active_modality_count: number;
  total_modality_slots: number;
  explainability_score_pct: number;
  overall_reliability_grade: string;
  reliability_rationale: string;
}

export interface AssistantMissingInfoRecommendation {
  missing_modalities: string[];
  improvement_potential: string;
  summary_recommendation: string;
  recommended_additions: string[];
}

export interface ClinicalAssistantReportResponse {
  report_id: string;
  case_id: string;
  is_demo: boolean;
  model_version: string;
  generated_at: string;
  assistant_narrative: string;
  prediction_summary: AssistantPredictionSummary;
  clinical_reasoning: AssistantReasoningSection;
  evidence: AssistantEvidenceSection;
  confidence_analysis: AssistantConfidenceAnalysis;
  missing_information: AssistantMissingInfoRecommendation;
  review_points: string[];
  safety_notice: string;
}

export interface AssistantChatMessage {
  role: "user" | "assistant";
  content: string;
}

export interface AssistantChatResponse {
  report_id: string;
  question: string;
  answer: string;
  supporting_evidence: string[];
  context_scope: string[];
  safety_blocked: boolean;
  safety_notice: string;
}

// ---------------- Phase 8 Research Validation & Dataset Explorer ----------------
export interface CurvePoint {
  x: number;
  y: number;
  threshold?: number | null;
}

export interface ConfusionMatrixMetrics {
  threshold: number;
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  accuracy: number;
  precision: number;
  recall_sensitivity: number;
  specificity: number;
  f1_score: number;
}

export interface ModelCurveBundle {
  model_id: string;
  display_name: string;
  track: string;
  cohort: string;
  evaluation_protocol: string;
  n_samples: number;
  roc_auc: number;
  average_precision: number;
  roc_points: CurvePoint[];
  pr_points: CurvePoint[];
  confusion_matrices: ConfusionMatrixMetrics[];
}

export interface CalibrationBin {
  bin_label: string;
  bin_lower: number;
  bin_upper: number;
  mean_predicted_prob?: number | null;
  empirical_positive_rate?: number | null;
  count: number;
}

export interface ConfidenceHistogramBin {
  bin_label: string;
  raw_count: number;
  calibrated_count: number;
}

export interface CalibrationSummaryRow {
  state: string;
  ece: number;
  mce: number;
  ace: number;
  brier_score: number;
  nll: number;
  mc_passes: number;
  mean_mc_std: number;
  mean_mutual_info: number;
}

export interface TriageTierRow {
  triage_tier: string;
  patient_count: number;
  pct_of_cohort: number;
  calibrated_accuracy: number;
  mean_mc_std: number;
  mean_entropy: number;
}

export interface UncertaintyHistogramBin {
  bin_label: string;
  count: number;
  correct_count: number;
  incorrect_count: number;
}

export interface FaithfulnessRow {
  perturbation: string;
  n_eligible: number;
  mean_abs_delta_p: number;
  std_abs_delta_p: number;
  median_abs_delta_p: number;
  decision_flip_rate_pct: number;
  faithful_gating_verified: boolean;
}

export interface AttentionWeightSummaryRow {
  modality: string;
  mean_weight_when_present?: number | null;
  sd_weight_when_present?: number | null;
  median_weight_when_present?: number | null;
  n_present: number;
  max_weight_when_absent?: number | null;
  n_absent: number;
  strict_zero_verified: boolean;
}

export interface StatisticalValidationRow {
  comparison: string;
  n_paired: number;
  proposed_roc_auc: number;
  proposed_auc_95ci: string;
  proposed_f1_95ci: string;
  proposed_acc_95ci: string;
  comparator_roc_auc: number;
  delta_auc: number;
  delong_z: number;
  delong_p_value: number;
  mcnemar_chi2: number;
  mcnemar_p_value: number;
  proposed_wins_comparator_losses: number;
  comparator_wins_proposed_losses: number;
}

export interface TimelinePhaseItem {
  phase: string;
  title: string;
  status: string;
  summary: string;
  verified_metric: string;
  artifact_source: string;
}

export interface PublicationEvidenceItem {
  gap_id: string;
  research_gap: string;
  proposed_solution: string;
  experiment_name: string;
  verified_evidence: string;
  limitation_or_honesty_note: string;
}

export interface ResearchOverviewKPIs {
  proposed_model_name: string;
  evaluation_protocol: string;
  cohort_size: number;
  accuracy: number;
  balanced_accuracy: number;
  precision: number;
  recall_sensitivity: number;
  specificity: number;
  f1_score: number;
  roc_auc: number;
  roc_auc_95ci: string;
  pr_auc: number;
  brier_score_raw: number;
  brier_score_calibrated: number;
  ece_raw: number;
  ece_calibrated: number;
  ece_reduction_pct: number;
  concat_baseline_auc: number;
  auc_delta_vs_concat: number;
  f1_delta_vs_concat: number;
  detached_core_params_m: number;
  detached_core_weight_mb: number;
  cpu_mean_ms: number;
  cpu_p95_ms: number;
  gpu_latency_status: string;
}

export interface ResearchMetricsResponse {
  source_dir: string;
  selected_threshold: number;
  overview: ResearchOverviewKPIs;
  curve_models: ModelCurveBundle[];
  calibration_summary: CalibrationSummaryRow[];
  calibration_raw_bins: CalibrationBin[];
  calibration_calibrated_bins: CalibrationBin[];
  confidence_histogram: ConfidenceHistogramBin[];
  triage_tiers: TriageTierRow[];
  uncertainty_histogram: UncertaintyHistogramBin[];
  faithfulness_ablation: FaithfulnessRow[];
  attention_weights: AttentionWeightSummaryRow[];
  statistical_validation: StatisticalValidationRow[];
  experiment_timeline: TimelinePhaseItem[];
  publication_evidence: PublicationEvidenceItem[];
}

export interface MultimodalComparisonRow {
  arch: string;
  model: string;
  rna_representation: string;
  rna_in_features: number;
  cv_roc_auc_mean: number;
  cv_roc_auc_sd: number;
  cv_f1_mean: number;
  cv_f1_sd: number;
  cv_acc_mean: number;
  cv_acc_sd: number;
  oof_roc_auc: number;
  oof_roc_auc_95ci: string;
  oof_pr_auc: number;
  oof_accuracy: number;
  oof_f1: number;
  oof_ece_raw: number;
  oof_ece_temp_scaled: number;
  oof_brier_raw: number;
  oof_brier_temp_scaled: number;
  total_parameters: number;
  weight_memory_mb: number;
}

export interface UnimodalBenchmarkRow {
  track: string;
  model_id: string;
  display_name: string;
  cohort: string;
  n_eval: number;
  evaluation_protocol: string;
  accuracy: number;
  balanced_accuracy: number;
  precision: number;
  recall_sensitivity: number;
  specificity: number;
  f1_score: number;
  roc_auc: number;
  pr_auc: number;
  brier_score: number;
  ece: number;
  total_parameters: number;
  weight_memory_mb: number;
  cv_roc_auc_mean_sd?: string | null;
}

export interface EfficiencyBenchmarkRow {
  family: string;
  component: string;
  total_parameters: number;
  params_m: number;
  weight_mb: number;
  total_macs?: number | null;
  mflops?: number | null;
  gflops?: number | null;
  cpu_mean_ms: number;
  cpu_p95_ms: number;
  gpu_latency_ms: string;
}

export interface ResearchComparisonResponse {
  multimodal_models: MultimodalComparisonRow[];
  unimodal_models: UnimodalBenchmarkRow[];
  efficiency_benchmarks: EfficiencyBenchmarkRow[];
  highlights: Record<string, string>;
}

export interface UltrasoundNoiseRow {
  noise_type: string;
  severity: string;
  sigma_or_prob: number;
  n_eval: number;
  accuracy: number;
  f1_score: number;
  roc_auc: number;
  auc_retention_pct: number;
}

export interface CalibrationAblationDelta {
  ece_raw: number;
  ece_calibrated: number;
  ece_reduction_pct: number;
  brier_raw: number;
  brier_calibrated: number;
  brier_reduction_pct: number;
  nll_raw: number;
  nll_calibrated: number;
  nll_reduction_pct: number;
}

export interface ResearchAblationResponse {
  rna_pca16_ablation: MultimodalComparisonRow[];
  fusion_strategy_ablation: MultimodalComparisonRow[];
  xai_faithfulness_ablation: FaithfulnessRow[];
  calibration_ablation: CalibrationAblationDelta;
  ultrasound_noise_ablation: UltrasoundNoiseRow[];
}

export interface MissingModalityRow {
  experiment_group: string;
  model_id: string;
  model_label: string;
  scenario: string;
  scenario_label: string;
  n_eligible: number;
  roc_auc: number;
  pr_auc: number;
  accuracy: number;
  f1_score: number;
  brier_score: number;
  ece: number;
  auc_retention_pct: number;
  f1_retention_pct: number;
}

export interface MissingModalityResponse {
  single_drop: MissingModalityRow[];
  multi_missing: MissingModalityRow[];
  summary: Record<string, string>;
}

export interface ModalityDatasetSummary {
  modality_key: string;
  display_name: string;
  task_type: string;
  unique_patients: number;
  readable_samples: number;
  train_patients: number;
  val_patients: number;
  test_patients: number;
  pct_of_patients: number;
}

export interface PairingCardinalityRow {
  modality_cardinality_k: number;
  label: string;
  cohort: string;
  patient_count: number;
  train_count: number;
  val_count: number;
  test_count: number;
  pct_of_cohort: number;
}

export interface CohortClassDistributionRow {
  cohort_name: string;
  task_type: string;
  positive_label: string;
  negative_label: string;
  total_evaluated: number;
  positive_count: number;
  negative_count: number;
  positive_rate_pct: number;
}

export interface DatasetExplorerResponse {
  total_unique_clean_patients: number;
  total_readable_samples: number;
  excluded_records_count: number;
  raw_numeric_collisions_prevented: string[];
  split_overlaps: Record<string, number>;
  split_patients: Record<string, number>;
  tcga_5fold_patients: Record<string, number>;
  modality_breakdown: ModalityDatasetSummary[];
  pairing_cardinality: PairingCardinalityRow[];
  class_distributions: CohortClassDistributionRow[];
  privacy_notice: string;
}

// ---------------- Phase 9 Advanced Explainable AI & What-If Simulation ----------------
export interface CounterfactualScenarioState {
  prediction: string;
  predicted_label: number;
  confidence: number;
  confidence_pct: number;
  raw_probability: number;
  mc_std: number;
  agreement_pct: number;
  triage_tier: string;
  active_modalities: string[];
  masked_modalities: string[];
  modality_weights: Record<string, number>;
}

export interface CounterfactualFactorItem {
  factor_type: string;
  name: string;
  display_name: string;
  current_value: string;
  counterfactual_value: string;
  probability_delta: number;
  confidence_delta_pct: number;
  flips_prediction: boolean;
  description: string;
}

export interface ReasoningStepItem {
  step_number: number;
  stage: string;
  title: string;
  status: string;
  clinician_description: string;
  researcher_description: string;
  metric_badge: string;
}

export interface CounterfactualResponse {
  report_id: string;
  is_demo: boolean;
  task_type: string;
  current_prediction: CounterfactualScenarioState;
  alternative_scenario: CounterfactualScenarioState;
  confidence_change: number;
  probability_delta: number;
  flips_prediction: boolean;
  decision_boundary_distance: number;
  robustness_assessment: string;
  important_factors: CounterfactualFactorItem[];
  counterfactual_summary: string;
  clinician_summary: string;
  researcher_detail: string;
  reasoning_timeline: ReasoningStepItem[];
  safety_notice: string;
}

export interface SimulationRequest {
  removed_modalities: string[];
  modified_features: Record<string, number | string>;
}

export interface SimulationResponse {
  report_id: string;
  is_demo: boolean;
  task_type: string;
  new_prediction: string;
  predicted_label: number;
  confidence: number;
  confidence_pct: number;
  difference: number;
  probability_delta: number;
  explanation: string;
  clinician_explanation: string;
  researcher_explanation: string;
  before: CounterfactualScenarioState;
  after: CounterfactualScenarioState;
  removed_modalities: string[];
  modified_features: Record<string, number | string>;
  modality_breakdown_after: ModalityBreakdownItem[];
  timeline_steps: ReasoningStepItem[];
  safety_notice: string;
}

export interface ModalityImpactItem {
  modality: string;
  display_name: string;
  source_type: string;
  present: boolean;
  attention_weight: number;
  importance: number;
  leave_one_out_confidence_delta?: number | null;
  leave_one_out_prediction?: string | null;
  flips_if_removed: boolean;
  plain_explanation: string;
  researcher_detail: string;
  xai_available: boolean;
}

export interface ModalityImpactResponse {
  report_id: string;
  is_demo: boolean;
  task_type: string;
  prediction: string;
  baseline_confidence: number;
  baseline_confidence_pct: number;
  modality: string;
  importance: number;
  attention_weight: number;
  impacts: ModalityImpactItem[];
  feature_drivers: TabularAttributionBundle[];
  reasoning_timeline: ReasoningStepItem[];
  safety_notice: string;
}

// ---------------- Phase 10 Observability, Monitoring, Admin & MLOps ----------------
export interface AuditLogItem {
  id: string;
  event_type: string;
  request_id?: string | null;
  user_id?: string | null;
  endpoint: string;
  method: string;
  status_code: number;
  latency_ms: number;
  model_time_ms?: number | null;
  level: string;
  message: string;
  detail_json?: Record<string, unknown> | null;
  created_at: string;
}

export interface AuditLogsResponse {
  total_logs: number;
  filtered_count: number;
  error_count: number;
  warning_count: number;
  logs: AuditLogItem[];
}

export interface UsageBucket {
  label: string;
  requests: number;
  predictions: number;
  errors: number;
}

export interface DistributionBucket {
  label: string;
  count: number;
  pct: number;
}

export interface MonitoringMetricsResponse {
  generated_at: string;
  total_requests: number;
  total_predictions: number;
  persisted_reports_count: number;
  average_latency_ms: number;
  p95_latency_ms: number;
  average_model_time_ms?: number | null;
  average_confidence?: number | null;
  success_rate_pct: number;
  failure_rate_pct: number;
  queue_depth: number;
  daily_usage: UsageBucket[];
  weekly_usage: UsageBucket[];
  monthly_usage: UsageBucket[];
  prediction_distribution: DistributionBucket[];
  case_distribution: DistributionBucket[];
  user_distribution: DistributionBucket[];
  triage_distribution: DistributionBucket[];
}

export interface AdminUserSummary {
  id: string;
  name: string;
  email: string;
  role: string;
  created_at: string;
  case_count: number;
  report_count: number;
}

export interface AdminOverviewResponse {
  generated_at: string;
  environment: string;
  deployment_version: string;
  model_status: string;
  api_status: string;
  database_status: string;
  total_users: number;
  total_patients: number;
  total_cases: number;
  total_reports: number;
  total_audit_logs: number;
  role_breakdown: Record<string, number>;
  users: AdminUserSummary[];
  recent_reports: Array<Record<string, unknown>>;
  recent_cases: Array<Record<string, unknown>>;
}

export interface MLOpsModelSpec {
  model_id: string;
  display_name: string;
  category: string;
  version: string;
  is_active: boolean;
  framework: string;
  checkpoint_path: string;
  sha256_hash: string;
  saved_at_utc: string;
  dataset_version: string;
  input_shape: string;
  output_classes: string[];
  parameter_count?: number | null;
  memory_mb: number;
  cpu_mean_latency_ms?: number | null;
  evaluated_auc?: string | null;
  switch_supported: boolean;
}

export interface MLOpsRegistryResponse {
  generated_at: string;
  active_model_id: string;
  active_model_name: string;
  framework_version: string;
  device: string;
  dataset_version: string;
  models: MLOpsModelSpec[];
  switching_architecture_note: string;
}

export interface MLOpsSwitchPreviewResponse {
  current_active_model: string;
  requested_model_id: string;
  valid_target: boolean;
  live_hot_swap_enabled: boolean;
  message: string;
  target_spec: MLOpsModelSpec;
}

export interface ApiVersionInfo {
  service: string;
  active_api_version: string;
  supported_versions: string[];
  legacy_root_routes_active: boolean;
  v1_prefix: string;
  v2_prefix: string;
  capabilities: Record<string, string[]>;
}

// ---------------- Phase 11 Enterprise Hospital SaaS Types ----------------
export interface OrganizationSummary {
  id: string;
  name: string;
  org_type: string;
  hospital_code: string;
  address?: string | null;
  contact_info?: string | null;
  status: "active" | "inactive" | "suspended" | string;
  subscription_plan: string;
  created_by?: string | null;
  created_at: string;
  users_count: number;
  departments_count: number;
  patients_count: number;
  cases_count: number;
  reports_count: number;
}

export interface DepartmentSummary {
  id: string;
  organization_id: string;
  name: string;
  head_user_id?: string | null;
  head_user_name?: string | null;
  description?: string | null;
  created_at: string;
  member_count: number;
  case_count: number;
  patient_count: number;
  members: Array<{ id: string; name: string; email: string; role: string }>;
}

export interface OrganizationUserItem {
  id: string;
  name: string;
  email: string;
  role: string;
  organization_id: string;
  department_id?: string | null;
  department_name?: string | null;
  status: string;
  invited_by?: string | null;
  created_at: string;
}

export interface PermissionMatrixResponse {
  all_permissions: string[];
  roles: Record<string, string[]>;
  role_descriptions: Record<string, string>;
}

export interface ClinicalNoteItem {
  id: string;
  case_id: string;
  organization_id: string;
  author_id: string;
  author_name: string;
  author_role: string;
  note_type: "clinical" | "radiology" | "research" | "review" | string;
  content: string;
  visibility: "organization" | "department" | "private" | string;
  version: number;
  created_at: string;
  updated_at: string;
}

export interface CaseCommentItem {
  id: string;
  case_id: string;
  organization_id: string;
  author_id: string;
  author_name: string;
  author_role: string;
  parent_comment_id?: string | null;
  content: string;
  mentions: string[];
  is_internal: boolean;
  created_at: string;
}

export interface CaseTimelineEventItem {
  id: string;
  case_id: string;
  organization_id: string;
  actor_id?: string | null;
  actor_name?: string | null;
  event_type: string;
  title: string;
  description: string;
  metadata?: Record<string, unknown> | null;
  created_at: string;
}

export interface NotificationItem {
  id: string;
  user_id: string;
  organization_id: string;
  title: string;
  message: string;
  resource_type?: string | null;
  resource_id?: string | null;
  is_read: boolean;
  created_at: string;
}

export interface EnterpriseAuditLogItem {
  id: string;
  organization_id: string;
  user_id?: string | null;
  user_email?: string | null;
  user_role?: string | null;
  action: string;
  resource_type: string;
  resource_id?: string | null;
  ip_address: string;
  status: string;
  detail?: Record<string, unknown> | null;
  created_at: string;
}

export interface EnterpriseWorkspaceResponse {
  user_role: string;
  organization_id: string;
  organization_name: string;
  department_id?: string | null;
  department_name?: string | null;
  permissions: string[];
  today_cases_count: number;
  high_risk_cases_count: number;
  pending_reviews_count: number;
  unread_notifications_count: number;
  assigned_cases: Array<Record<string, unknown>>;
  pending_reviews: Array<Record<string, unknown>>;
  recent_activity: CaseTimelineEventItem[];
  notifications: NotificationItem[];
  recent_reports: Array<Record<string, unknown>>;
}
