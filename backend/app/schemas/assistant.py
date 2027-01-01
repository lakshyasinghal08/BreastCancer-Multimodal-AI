"""Pydantic schemas for the Phase 7 AI Clinical Assistant & Reasoning Layer."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field

MEDICAL_SAFETY_NOTICE = (
    "AI-generated information is for clinical decision support only and does not replace "
    "professional medical judgement."
)


class AssistantPredictionSummary(BaseModel):
    report_id: str
    patient_identifier: str
    task_type: str
    prediction: str
    predicted_label: int
    confidence: float
    confidence_pct: float
    risk_level: str
    triage_tier: str
    triage_code: str
    triage_action_headline: str


class AssistantReasoningSection(BaseModel):
    patient_profile_summary: str
    available_information: List[str] = Field(default_factory=list)
    missing_information_list: List[str] = Field(default_factory=list)
    prediction_interpretation: str
    confidence_interpretation: str
    main_contributing_factors: List[str] = Field(default_factory=list)
    risk_level: str
    suggested_review_points: List[str] = Field(default_factory=list)
    counter_evidence_title: str
    counter_evidence_explanation: str


class AssistantContributingFactor(BaseModel):
    modality_key: str
    display_name: str
    attention_weight: float
    influence_pct: float
    role_summary: str
    key_drivers: List[str] = Field(default_factory=list)


class AssistantEvidenceSection(BaseModel):
    dominant_modality: Optional[str] = None
    dominant_influence_pct: Optional[float] = None
    top_contributing_factors: List[AssistantContributingFactor] = Field(default_factory=list)
    top_biomarker_drivers: List[str] = Field(default_factory=list)
    visual_xai_summary: List[str] = Field(default_factory=list)


class AssistantConfidenceAnalysis(BaseModel):
    ai_confidence_pct: float
    model_stability: str
    mc_uncertainty_std: float
    mc_agreement_pct: float
    data_completeness_pct: float
    active_modality_count: int
    total_modality_slots: int = 7
    explainability_score_pct: float
    overall_reliability_grade: str
    reliability_rationale: str


class AssistantMissingInfoRecommendation(BaseModel):
    missing_modalities: List[str] = Field(default_factory=list)
    improvement_potential: str
    summary_recommendation: str
    recommended_additions: List[str] = Field(default_factory=list)


class ClinicalAssistantReportResponse(BaseModel):
    report_id: str
    case_id: str
    is_demo: bool = False
    model_version: str
    generated_at: str
    assistant_narrative: str
    prediction_summary: AssistantPredictionSummary
    clinical_reasoning: AssistantReasoningSection
    evidence: AssistantEvidenceSection
    confidence_analysis: AssistantConfidenceAnalysis
    missing_information: AssistantMissingInfoRecommendation
    review_points: List[str] = Field(default_factory=list)
    safety_notice: str = MEDICAL_SAFETY_NOTICE


class AssistantChatMessage(BaseModel):
    role: str
    content: str


class AssistantChatRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=600)
    history: List[AssistantChatMessage] = Field(default_factory=list, max_length=10)


class AssistantChatResponse(BaseModel):
    report_id: str
    question: str
    answer: str
    supporting_evidence: List[str] = Field(default_factory=list)
    context_scope: List[str] = Field(default_factory=list)
    safety_blocked: bool = False
    safety_notice: str = MEDICAL_SAFETY_NOTICE
