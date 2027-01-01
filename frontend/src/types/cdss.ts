export type TaskType = "diagnosis" | "t_stage" | "survival";
export type UserRole = "doctor" | "researcher" | "admin";
export type CaseStatus = "created" | "analyzed" | "reviewed" | "archived";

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
  available_modalities: string[];
  task_type: TaskType;
  status: CaseStatus | string;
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
  notes?: string | null;
  created_at: string;
  cases: CaseSummaryResponse[];
}

export interface CaseDetailResponse {
  id: string;
  patient_id: string;
  patient_identifier: string;
  created_by: string;
  available_modalities: string[];
  task_type: TaskType;
  status: CaseStatus | string;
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
  api_status: string;
  inference_engine_status: string;
  device: string;
  active_parameters: number;
  detached_pipeline_parameters: number;
  memory_rss_mb?: number | null;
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
