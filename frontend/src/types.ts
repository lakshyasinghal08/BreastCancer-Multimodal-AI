export type TaskType = "diagnosis" | "t_stage" | "survival";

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
