"""EHR tabular expert networks."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class EHRExpertMLP(nn.Module):
    """Residual MLP for structured oncology EHR features."""

    def __init__(
        self,
        in_features: int = 16,
        d_embed: int = 128,
        num_classes: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.d_embed = d_embed
        self.num_classes = num_classes

        self.in_proj = nn.Sequential(
            nn.Linear(in_features, d_embed),
            nn.LayerNorm(d_embed),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res1_fc1 = nn.Linear(d_embed, d_embed)
        self.res1_ln1 = nn.LayerNorm(d_embed)
        self.res1_gelu = nn.GELU()
        self.res1_drop = nn.Dropout(dropout)
        self.res1_fc2 = nn.Linear(d_embed, d_embed)
        self.res1_ln2 = nn.LayerNorm(d_embed)

        self.res2_fc1 = nn.Linear(d_embed, 64)
        self.res2_ln1 = nn.LayerNorm(64)
        self.res2_gelu = nn.GELU()
        self.res2_drop = nn.Dropout(dropout)
        self.res2_fc2 = nn.Linear(64, d_embed)
        self.res2_ln2 = nn.LayerNorm(d_embed)

        self.classifier = nn.Sequential(
            nn.Linear(d_embed, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Project EHR attributes into the unified 128-D latent space."""
        h = self.in_proj(x)
        h = F.gelu(
            h + self.res1_ln2(self.res1_fc2(self.res1_drop(self.res1_gelu(self.res1_ln1(self.res1_fc1(h))))))
        )
        h = F.gelu(
            h + self.res2_ln2(self.res2_fc2(self.res2_drop(self.res2_gelu(self.res2_ln1(self.res2_fc1(h))))))
        )
        return h

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.extract_features(x)
        return self.classifier(feat), feat


class TCGAEHREncoder(nn.Module):
    """Lightweight EHR encoder used in LightweightMultimodalNet."""

    def __init__(self, in_features: int = 16, d_embed: int = 128, dropout: float = 0.1) -> None:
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
