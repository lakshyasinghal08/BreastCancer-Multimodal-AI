"""Clinical FNA biometric expert networks."""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from src.models.common import ResidualMLPBlock


class ClinicalDiagnosticMLP(nn.Module):
    """Residual MLP for 30 Wisconsin Breast Cancer FNA clinical features."""

    def __init__(
        self,
        in_features: int = 30,
        hidden_dims: Optional[List[int]] = None,
        d_embed: int = 128,
        num_classes: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64, 32]
        self.in_features = in_features
        self.hidden_dims = hidden_dims
        self.d_embed = d_embed
        self.num_classes = num_classes

        self.input_layer = nn.Sequential(
            nn.Linear(in_features, hidden_dims[0]),
            nn.LayerNorm(hidden_dims[0]),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        blocks = [
            ResidualMLPBlock(hidden_dims[i], hidden_dims[i + 1], dropout=dropout)
            for i in range(len(hidden_dims) - 1)
        ]
        self.residual_blocks = nn.Sequential(*blocks)
        self.embed_proj = nn.Sequential(
            nn.Linear(hidden_dims[-1], d_embed),
            nn.LayerNorm(d_embed),
            nn.GELU(),
        )
        self.classifier_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_embed, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, num_classes),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Project clinical features into the unified 128-D latent space."""
        return self.embed_proj(self.residual_blocks(self.input_layer(x)))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        embed = self.extract_features(x)
        logits = self.classifier_head(embed)
        return logits, embed


class ClinicalFNAEncoder(nn.Module):
    """Lightweight FNA feature encoder used in LightweightMultimodalNet."""

    def __init__(self, in_features: int = 30, d_embed: int = 128, dropout: float = 0.1) -> None:
        super().__init__()
        self.in_features = in_features
        self.d_embed = d_embed
        self.net = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, d_embed),
            nn.LayerNorm(d_embed),
            nn.GELU(),
        )
        self.skip = nn.Linear(in_features, d_embed)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)
