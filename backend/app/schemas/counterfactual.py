"""Pydantic schemas for Phase 9 Advanced Explainable AI, Counterfactuals & What-If Simulation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from .cdss import ModalityBreakdownItem, TabularAttributionBundle

EXPLAINABILITY_SAFETY_NOTICE = (
    "These explanations describe AI model behaviour and are not medical recommendations."
)


class CounterfactualScenarioState(BaseModel):
    prediction: str
    predicted_label: int
    confidence: float
    confidence_pct: float
    raw_probability: float
    mc_std: float
    agreement_pct: float
    triage_tier: str
    active_modalities: List[str] = Field(default_factory=list)
    masked_modalities: List[str] = Field(default_factory=list)
    modality_weights: Dict[str, float] = Field(default_factory=dict)


class CounterfactualFactorItem(BaseModel):
    factor_type: str  # "modality" | "feature"
    name: str
    display_name: str
    current_value: str
    counterfactual_value: str
    probability_delta: float
    confidence_delta_pct: float
    flips_prediction: bool
    description: str


class ReasoningStepItem(BaseModel):
    step_number: int
    stage: str
    title: str
    status: str
    clinician_description: str
    researcher_description: str
    metric_badge: str


class CounterfactualResponse(BaseModel):
    report_id: str
    is_demo: bool = False
    task_type: str
    current_prediction: CounterfactualScenarioState
    alternative_scenario: CounterfactualScenarioState
    confidence_change: float
    probability_delta: float
    flips_prediction: bool
    decision_boundary_distance: float
    robustness_assessment: str
    important_factors: List[CounterfactualFactorItem] = Field(default_factory=list)
    counterfactual_summary: str
    clinician_summary: str
    researcher_detail: str
    reasoning_timeline: List[ReasoningStepItem] = Field(default_factory=list)
    safety_notice: str = EXPLAINABILITY_SAFETY_NOTICE


class SimulationRequest(BaseModel):
    removed_modalities: List[str] = Field(default_factory=list)
    modified_features: Dict[str, Any] = Field(default_factory=dict)


class SimulationResponse(BaseModel):
    report_id: str
    is_demo: bool = False
    task_type: str
    new_prediction: str
    predicted_label: int
    confidence: float
    confidence_pct: float
    difference: float
    probability_delta: float
    explanation: str
    clinician_explanation: str
    researcher_explanation: str
    before: CounterfactualScenarioState
    after: CounterfactualScenarioState
    removed_modalities: List[str] = Field(default_factory=list)
    modified_features: Dict[str, Any] = Field(default_factory=dict)
    modality_breakdown_after: List[ModalityBreakdownItem] = Field(default_factory=list)
    timeline_steps: List[ReasoningStepItem] = Field(default_factory=list)
    safety_notice: str = EXPLAINABILITY_SAFETY_NOTICE


class ModalityImpactItem(BaseModel):
    modality: str
    display_name: str
    source_type: str
    present: bool
    attention_weight: float
    importance: float
    leave_one_out_confidence_delta: Optional[float] = None
    leave_one_out_prediction: Optional[str] = None
    flips_if_removed: bool = False
    plain_explanation: str
    researcher_detail: str
    xai_available: bool = False


class ModalityImpactResponse(BaseModel):
    report_id: str
    is_demo: bool = False
    task_type: str
    prediction: str
    baseline_confidence: float
    baseline_confidence_pct: float
    modality: str
    importance: float
    attention_weight: float
    impacts: List[ModalityImpactItem] = Field(default_factory=list)
    feature_drivers: List[TabularAttributionBundle] = Field(default_factory=list)
    reasoning_timeline: List[ReasoningStepItem] = Field(default_factory=list)
    safety_notice: str = EXPLAINABILITY_SAFETY_NOTICE
