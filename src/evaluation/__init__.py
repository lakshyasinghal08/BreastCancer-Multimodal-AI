"""Evaluation metrics, statistical significance testing, and model profiling."""

from src.evaluation.metrics import (
    compute_bootstrap_confidence_interval,
    compute_classification_metrics,
    precision_recall_points,
    roc_curve_points,
)
from src.evaluation.profiler import ModelProfiler
from src.evaluation.robustness import apply_ultrasound_noise
from src.evaluation.statistics import delong_roc_test, mcnemar_test
from src.evaluation.xai_faithfulness import evaluate_modality_faithfulness

__all__ = [
    "ModelProfiler",
    "apply_ultrasound_noise",
    "compute_bootstrap_confidence_interval",
    "compute_classification_metrics",
    "delong_roc_test",
    "evaluate_modality_faithfulness",
    "mcnemar_test",
    "precision_recall_points",
    "roc_curve_points",
]
