"""Training infrastructure, losses, optimization, checkpointing, and callbacks."""

from src.training.callbacks import EarlyStoppingController, ExperimentTracker
from src.training.checkpoints import CheckpointManager, discover_checkpoints
from src.training.cross_validation import export_cross_validation_reports, run_tabular_kfold_cv
from src.training.losses import (
    ClassBalancedLoss,
    FocalLoss,
    LabelSmoothingCrossEntropy,
    LossFactory,
    WeightedBCELoss,
)
from src.training.optimization import (
    GradientDiagnostics,
    MixedPrecisionManager,
    ModelEMA,
    OptimizerFactory,
    SchedulerFactory,
    WarmupCosineScheduler,
    WeightInitializer,
)
from src.training.pretraining_audit import run_pretraining_modality_audit
from src.training.tensorboard_logger import TensorBoardLogger
from src.training.trainer import MultimodalTrainer
from src.training.unimodal_trainer import (
    UnimodalTrainer,
    apply_seeded_weight_init,
    compute_inverse_frequency_weights,
    evaluate_unimodal_expert,
    load_unimodal_checkpoint,
)

__all__ = [
    "CheckpointManager",
    "ClassBalancedLoss",
    "EarlyStoppingController",
    "ExperimentTracker",
    "FocalLoss",
    "GradientDiagnostics",
    "LabelSmoothingCrossEntropy",
    "LossFactory",
    "MixedPrecisionManager",
    "ModelEMA",
    "MultimodalTrainer",
    "OptimizerFactory",
    "SchedulerFactory",
    "TensorBoardLogger",
    "UnimodalTrainer",
    "WarmupCosineScheduler",
    "WeightInitializer",
    "WeightedBCELoss",
    "apply_seeded_weight_init",
    "compute_inverse_frequency_weights",
    "discover_checkpoints",
    "evaluate_unimodal_expert",
    "export_cross_validation_reports",
    "load_unimodal_checkpoint",
    "run_pretraining_modality_audit",
    "run_tabular_kfold_cv",
]
