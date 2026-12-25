"""Shared neural network building blocks used across unimodal and fusion architectures."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Depthwise-separable inverted residual block with BatchNorm and GELU."""

    def __init__(self, in_c: int, out_c: int, stride: int = 1, expansion: int = 2) -> None:
        super().__init__()
        mid_c = in_c * expansion
        self.use_residual = stride == 1 and in_c == out_c
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, mid_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.GELU(),
            nn.Conv2d(mid_c, mid_c, kernel_size=3, stride=stride, padding=1, groups=mid_c, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.GELU(),
            nn.Conv2d(mid_c, out_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_c),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv(x) if self.use_residual else self.conv(x)


class ResidualMLPBlock(nn.Module):
    """Pre-norm residual dense block for tabular biomedical features."""

    def __init__(self, in_features: int, out_features: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_features)
        self.linear1 = nn.Linear(in_features, out_features)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.linear2 = nn.Linear(out_features, out_features)
        self.skip = nn.Linear(in_features, out_features) if in_features != out_features else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.skip(x)
        h = self.linear2(self.drop(self.act(self.linear1(self.norm(x)))))
        return res + h


class LightweightVisionEncoder(nn.Module):
    """Lightweight depthwise-separable CNN projecting 2D medical images to d_embed latents."""

    def __init__(self, in_channels: int = 1, d_embed: int = 128, name: str = "VisionEncoder") -> None:
        super().__init__()
        self.name = name
        self.in_channels = in_channels
        self.d_embed = d_embed

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(
            ConvBlock(16, 32, stride=2, expansion=2),
            ConvBlock(32, 32, stride=1, expansion=2),
        )
        self.stage2 = nn.Sequential(
            ConvBlock(32, 64, stride=2, expansion=2),
            ConvBlock(64, 64, stride=1, expansion=2),
        )
        self.stage3 = nn.Sequential(
            ConvBlock(64, 128, stride=2, expansion=2),
            ConvBlock(128, 128, stride=1, expansion=2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Sequential(
            nn.Linear(128, d_embed),
            nn.LayerNorm(d_embed),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage1(h)
        h = self.stage2(h)
        h = self.stage3(h)
        h = self.pool(h).flatten(1)
        return self.proj(h)


class LightweightVisionClassifier(nn.Module):
    """Independent Phase 3 unimodal image classifier coupling LightweightVisionEncoder with MLP head."""

    def __init__(
        self,
        in_channels: int = 1,
        d_embed: int = 128,
        classifier_hidden_dim: int = 64,
        num_classes: int = 2,
        dropout: float = 0.15,
        name: str = "VisionClassifier",
    ) -> None:
        super().__init__()
        self.name = name
        self.in_channels = in_channels
        self.d_embed = d_embed
        self.num_classes = num_classes
        self.encoder = LightweightVisionEncoder(in_channels=in_channels, d_embed=d_embed, name=name)
        self.classifier_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_embed, classifier_hidden_dim),
            nn.LayerNorm(classifier_hidden_dim),
            nn.GELU(),
            nn.Linear(classifier_hidden_dim, num_classes),
        )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract d_embed latent representation from input image tensor."""
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        embed = self.extract_features(x)
        logits = self.classifier_head(embed)
        return logits, embed
