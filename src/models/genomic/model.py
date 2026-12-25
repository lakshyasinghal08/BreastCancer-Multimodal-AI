"""Genomic microarray and transcriptomic expert networks."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GenomicExpertNetwork(nn.Module):
    """Bottleneck residual network for high-dimensional microarray expression profiles."""

    def __init__(
        self,
        in_features: int = 54675,
        bottleneck_dim: int = 256,
        residual_dim: int = 128,
        latent_dim: int = 128,
        classifier_hidden_dim: int = 64,
        num_classes: int = 2,
        num_subtypes: int = 6,
        dropout_rate: float = 0.3,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.latent_dim = latent_dim
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, bottleneck_dim),
            nn.LayerNorm(bottleneck_dim),
            nn.GELU(),
            nn.Dropout(dropout_rate),
        )
        self.res_fc1 = nn.Linear(bottleneck_dim, residual_dim)
        self.res_ln1 = nn.LayerNorm(residual_dim)
        self.res_fc2 = nn.Linear(residual_dim, bottleneck_dim)
        self.res_ln2 = nn.LayerNorm(bottleneck_dim)
        self.res_drop = nn.Dropout(dropout_rate * 0.67)
        self.latent_proj = nn.Sequential(
            nn.Linear(bottleneck_dim, latent_dim),
            nn.LayerNorm(latent_dim),
        )
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, classifier_hidden_dim),
            nn.LayerNorm(classifier_hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(classifier_hidden_dim, num_classes),
        )
        self.subtype_head = nn.Sequential(
            nn.Linear(latent_dim, classifier_hidden_dim),
            nn.GELU(),
            nn.Linear(classifier_hidden_dim, num_subtypes),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Compress high-dimensional genomic probe vector into latent_dim."""
        h = self.input_proj(x)
        res = self.res_drop(F.gelu(self.res_ln1(self.res_fc1(h))))
        res = self.res_ln2(self.res_fc2(res))
        h = F.gelu(h + res)
        return self.latent_proj(h)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        emb = self.extract_features(x)
        return self.classifier(emb), self.subtype_head(emb), emb


class GenomicMicroarrayEncoder(nn.Module):
    """Lightweight genomic encoder used in LightweightMultimodalNet (331 features)."""

    def __init__(self, in_features: int = 331, d_embed: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.in_features = in_features
        self.d_embed = d_embed
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, d_embed),
            nn.LayerNorm(d_embed),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
