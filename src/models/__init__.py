"""Unified model registry across unimodal experts and multimodal fusion architectures."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch.nn as nn

from src.models.clinical import ClinicalDiagnosticMLP, ClinicalFNAEncoder
from src.models.common import ConvBlock, LightweightVisionClassifier, LightweightVisionEncoder, ResidualMLPBlock
from src.models.ehr import EHRExpertMLP, TCGAEHREncoder
from src.models.fusion import (
    BreastCancerMultimodalFusionNetwork,
    ConcatFusionNet,
    LateFusionEnsemble,
    LightweightMultimodalNet,
    MaskedAdaptiveGatedAttention,
    MultimodalLatentFusionJITWrapper,
    Unified7ModalityFusionNet,
    apply_modality_dropout,
)
from src.models.genomic import GenomicExpertNetwork, GenomicMicroarrayEncoder
from src.models.histopathology import HistopathologyClassifier, HistopathologyEncoder
from src.models.mammography import MammographyClassifier, MammographyEncoder
from src.models.mri import MRIClassifier, MRIEncoder
from src.models.ultrasound import UltrasoundClassifier, UltrasoundEncoder
from src.models.vision import ConfigurableVisionClassifier
from src.utils.exceptions import ConfigurationError


def build_expert_model(modality: str, config: Dict[str, Any]) -> nn.Module:
    """Instantiate a unimodal expert network from YAML configuration."""
    experts_cfg = config.get("experts", {})
    if modality not in experts_cfg:
        raise ConfigurationError(f"Unknown expert modality in config: {modality!r}")
    spec = experts_cfg[modality]
    latent_dim = int(spec.get("d_embed", config.get("unified_latent_dim", 128)))

    if modality == "mammography":
        return MammographyEncoder(in_channels=int(spec.get("in_channels", 1)), d_embed=latent_dim)
    if modality == "ultrasound":
        return UltrasoundEncoder(in_channels=int(spec.get("in_channels", 1)), d_embed=latent_dim)
    if modality == "histopathology":
        return HistopathologyEncoder(in_channels=int(spec.get("in_channels", 3)), d_embed=latent_dim)
    if modality == "mri":
        return MRIEncoder(in_channels=int(spec.get("in_channels", 1)), d_embed=latent_dim)
    if modality == "clinical":
        return ClinicalDiagnosticMLP(
            in_features=int(spec.get("in_features", 30)),
            hidden_dims=list(spec.get("hidden_dims", [128, 64, 32])),
            d_embed=latent_dim,
            num_classes=int(config.get("num_classes", 2)),
            dropout=float(spec.get("dropout", 0.15)),
        )
    if modality == "ehr":
        return EHRExpertMLP(
            in_features=int(spec.get("in_features", 16)),
            d_embed=latent_dim,
            num_classes=int(config.get("num_classes", 2)),
            dropout=float(spec.get("dropout", 0.15)),
        )
    if modality == "genomic":
        return GenomicExpertNetwork(
            in_features=int(spec.get("in_features", 54675)),
            bottleneck_dim=int(spec.get("bottleneck_dim", 256)),
            residual_dim=int(spec.get("residual_dim", 128)),
            latent_dim=int(spec.get("latent_dim", latent_dim)),
            classifier_hidden_dim=int(spec.get("classifier_hidden_dim", 64)),
            num_classes=int(config.get("num_classes", 2)),
            num_subtypes=int(config.get("num_subtypes", 6)),
            dropout_rate=float(spec.get("dropout", 0.30)),
        )
    raise ConfigurationError(f"Unsupported modality: {modality!r}")


def build_unimodal_expert(
    modality: str,
    config: Dict[str, Any],
    in_features: Optional[int] = None,
) -> nn.Module:
    """Instantiate a standalone supervised unimodal expert (forward -> logits, embed)."""
    mod_key = modality.lower()
    experts_cfg = config.get("experts", {})
    if mod_key not in experts_cfg:
        raise ConfigurationError(f"Unknown expert modality in config: {modality!r}")
    spec = experts_cfg[mod_key]
    latent_dim = int(spec.get("d_embed", config.get("unified_latent_dim", 128)))
    hidden_dim = int(spec.get("classifier_hidden_dim", 64))
    dropout = float(spec.get("dropout", 0.15))
    num_classes = int(config.get("num_classes", 2))
    backbone = str(spec.get("backbone", "lightweight")).lower().strip()

    if mod_key in ("mammography", "ultrasound", "histopathology", "mri") and backbone != "lightweight":
        return ConfigurableVisionClassifier(
            backbone=backbone,
            in_channels=int(spec.get("in_channels", 3 if mod_key == "histopathology" else 1)),
            d_embed=latent_dim,
            classifier_hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout,
            name=mod_key.title(),
        )

    if mod_key == "mammography":
        return MammographyClassifier(
            in_channels=int(spec.get("in_channels", 1)),
            d_embed=latent_dim,
            classifier_hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout,
        )
    if mod_key == "ultrasound":
        return UltrasoundClassifier(
            in_channels=int(spec.get("in_channels", 1)),
            d_embed=latent_dim,
            classifier_hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout,
        )
    if mod_key == "histopathology":
        return HistopathologyClassifier(
            in_channels=int(spec.get("in_channels", 3)),
            d_embed=latent_dim,
            classifier_hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout,
        )
    if mod_key == "mri":
        return MRIClassifier(
            in_channels=int(spec.get("in_channels", 1)),
            d_embed=latent_dim,
            classifier_hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout,
        )
    if mod_key in ("clinical", "ehr", "genomic"):
        cfg_copy = dict(config)
        experts_copy = dict(experts_cfg)
        spec_copy = dict(spec)
        if in_features is not None:
            spec_copy["in_features"] = int(in_features)
        experts_copy[mod_key] = spec_copy
        cfg_copy["experts"] = experts_copy
        return build_expert_model(mod_key, cfg_copy)
    raise ConfigurationError(f"Unsupported modality: {modality!r}")


def build_fusion_model(config: Dict[str, Any], load_pretrained_experts: bool = False) -> nn.Module:
    """Instantiate the configured multimodal fusion network from YAML configuration."""
    fusion_cfg = config.get("fusion", {})
    arch = fusion_cfg.get("architecture", "BreastCancerMultimodalFusionNetwork")
    if arch == "LightweightMultimodalNet":
        lw = config.get("lightweight_multimodal", {})
        return LightweightMultimodalNet(
            d_embed=int(lw.get("d_embed", 128)),
            num_classes=int(config.get("num_classes", 2)),
            num_heads=int(lw.get("num_heads", 4)),
            dropout=float(lw.get("dropout", 0.10)),
            genomic_in_features=int(lw.get("genomic_in_features", 331)),
        )
    default_ckpt_dir = Path(config.get("paths", {}).get("checkpoints_dir", "outputs/checkpoints")) / "phase3"
    models_dir = config.get("paths", {}).get("models_dir", str(default_ckpt_dir))
    return BreastCancerMultimodalFusionNetwork(
        models_dir=models_dir,
        d_embed=int(fusion_cfg.get("d_embed", 128)),
        num_heads=int(fusion_cfg.get("num_heads", 4)),
        num_layers=int(fusion_cfg.get("num_layers", 2)),
        d_ff=int(fusion_cfg.get("d_ff", 256)),
        num_classes=int(config.get("num_classes", 2)),
        num_subtypes=int(config.get("num_subtypes", 6)),
        dropout=float(fusion_cfg.get("dropout", 0.15)),
        load_pretrained_experts=load_pretrained_experts,
        num_modalities=int(fusion_cfg.get("num_modalities", 7)),
        modality_dropout_prob=float(fusion_cfg.get("modality_dropout_prob", 0.0)),
    )


__all__ = [
    "BreastCancerMultimodalFusionNetwork",
    "ClinicalDiagnosticMLP",
    "ClinicalFNAEncoder",
    "ConcatFusionNet",
    "ConfigurableVisionClassifier",
    "ConvBlock",
    "EHRExpertMLP",
    "GenomicExpertNetwork",
    "GenomicMicroarrayEncoder",
    "HistopathologyClassifier",
    "HistopathologyEncoder",
    "LateFusionEnsemble",
    "LightweightMultimodalNet",
    "LightweightVisionClassifier",
    "LightweightVisionEncoder",
    "MRIClassifier",
    "MRIEncoder",
    "MammographyClassifier",
    "MammographyEncoder",
    "MaskedAdaptiveGatedAttention",
    "MultimodalLatentFusionJITWrapper",
    "ResidualMLPBlock",
    "TCGAEHREncoder",
    "UltrasoundClassifier",
    "UltrasoundEncoder",
    "Unified7ModalityFusionNet",
    "apply_modality_dropout",
    "build_expert_model",
    "build_fusion_model",
    "build_unimodal_expert",
]
