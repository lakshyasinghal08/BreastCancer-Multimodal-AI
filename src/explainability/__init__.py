"""Genuine gradient, attribution, hook preparation, and attention explainability tools."""

from src.explainability.attention import compute_attention_rollout, extract_modality_contributions
from src.explainability.gradcam import GradCAM, GradCAMPlusPlus
from src.explainability.hooks import ExplainabilityHookManager, find_target_vision_layer
from src.explainability.integrated_gradients import compute_integrated_gradients
from src.explainability.shap_explainer import compute_mc_dropout_uncertainty, compute_permutation_shap

__all__ = [
    "ExplainabilityHookManager",
    "GradCAM",
    "GradCAMPlusPlus",
    "compute_attention_rollout",
    "compute_integrated_gradients",
    "compute_mc_dropout_uncertainty",
    "compute_permutation_shap",
    "extract_modality_contributions",
    "find_target_vision_layer",
]
