"""Configurable pure-PyTorch vision backbones for standalone imaging experts."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from src.models.common import ConvBlock, LightweightVisionEncoder
from src.utils.exceptions import ConfigurationError

SUPPORTED_VISION_BACKBONES: Tuple[str, ...] = (
    "lightweight",
    "efficientnet",
    "resnet",
    "convnext",
    "densenet",
    "mobilenet",
    "vit",
)


class _SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention block for EfficientNet-style backbones."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(4, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(mid, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.pool(x))


class _MBConvBlock(nn.Module):
    """Mobile inverted bottleneck block with optional Squeeze-and-Excitation."""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        stride: int = 1,
        expand_ratio: int = 2,
        use_se: bool = True,
    ) -> None:
        super().__init__()
        mid_c = in_c * expand_ratio
        self.use_res = stride == 1 and in_c == out_c
        layers: list[nn.Module] = [
            nn.Conv2d(in_c, mid_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.SiLU(),
            nn.Conv2d(mid_c, mid_c, kernel_size=3, stride=stride, padding=1, groups=mid_c, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.SiLU(),
        ]
        if use_se:
            layers.append(_SEBlock(mid_c))
        layers.extend([nn.Conv2d(mid_c, out_c, kernel_size=1, bias=False), nn.BatchNorm2d(out_c)])
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x) if self.use_res else self.block(x)


class _ResNetBasicBlock(nn.Module):
    """Residual 3x3 basic convolutional block."""

    def __init__(self, in_c: int, out_c: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.shortcut: nn.Module = (
            nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
            if stride != 1 or in_c != out_c
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.shortcut(x))


class _ConvNeXtBlock(nn.Module):
    """Depthwise 7x7 + pointwise inverted-bottleneck ConvNeXt-style block."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.GroupNorm(1, dim)
        self.pw1 = nn.Conv2d(dim, dim * 2, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(dim * 2, dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pw2(self.act(self.pw1(self.norm(self.dwconv(x)))))
        return x + h


class _DenseStage(nn.Module):
    """DenseNet-style feature-concatenating convolutional stage."""

    def __init__(self, in_c: int, growth_rate: int = 16, num_layers: int = 3) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        c = in_c
        for _ in range(num_layers):
            self.layers.append(
                nn.Sequential(
                    nn.BatchNorm2d(c),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(c, growth_rate, kernel_size=3, padding=1, bias=False),
                )
            )
            c += growth_rate
        self.out_channels = c

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = [x]
        for layer in self.layers:
            feats.append(layer(torch.cat(feats, dim=1)))
        return torch.cat(feats, dim=1)


class _CNNVisionEncoder(nn.Module):
    """Unified multi-stage CNN encoder parameterized by stem, stages, and target CAM layer."""

    def __init__(
        self,
        stem: nn.Module,
        stages: nn.Sequential,
        out_channels: int,
        d_embed: int,
        name: str,
    ) -> None:
        super().__init__()
        self.name = name
        self.stem = stem
        self.stage3 = stages
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.proj = nn.Sequential(
            nn.Linear(out_channels, d_embed),
            nn.LayerNorm(d_embed),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.stage3(h)
        return self.proj(self.pool(h).flatten(1))


class _ViTVisionEncoder(nn.Module):
    """Compact Patch-Embedding Vision Transformer encoder returning (B, d_embed)."""

    def __init__(
        self,
        in_channels: int = 1,
        d_embed: int = 128,
        patch_size: int = 16,
        num_layers: int = 2,
        num_heads: int = 4,
        name: str = "ViTEncoder",
    ) -> None:
        super().__init__()
        self.name = name
        self.patch_embed = nn.Conv2d(in_channels, d_embed, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(d_embed)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_embed,
            nhead=num_heads,
            dim_feedforward=d_embed * 2,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.proj = nn.Sequential(nn.LayerNorm(d_embed), nn.GELU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2)
        h = self.transformer(self.norm(tokens))
        return self.proj(h.mean(dim=1))


def build_vision_encoder(
    backbone: str,
    in_channels: int = 1,
    d_embed: int = 128,
    name: str = "Vision",
) -> nn.Module:
    """Instantiate a pure-PyTorch vision encoder from a backbone family name."""
    key = backbone.lower().strip()
    if key == "lightweight":
        return LightweightVisionEncoder(in_channels=in_channels, d_embed=d_embed, name=name)

    stem = nn.Sequential(
        nn.Conv2d(in_channels, 24, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(24),
        nn.GELU(),
    )
    if key == "efficientnet":
        stages = nn.Sequential(
            _MBConvBlock(24, 32, stride=2, expand_ratio=2, use_se=True),
            _MBConvBlock(32, 64, stride=2, expand_ratio=2, use_se=True),
            _MBConvBlock(64, 128, stride=2, expand_ratio=2, use_se=True),
        )
        return _CNNVisionEncoder(stem, stages, 128, d_embed, f"{name}_EfficientNet")
    if key == "mobilenet":
        stages = nn.Sequential(
            _MBConvBlock(24, 32, stride=2, expand_ratio=2, use_se=False),
            _MBConvBlock(32, 64, stride=2, expand_ratio=2, use_se=False),
            _MBConvBlock(64, 128, stride=2, expand_ratio=2, use_se=False),
        )
        return _CNNVisionEncoder(stem, stages, 128, d_embed, f"{name}_MobileNet")
    if key == "resnet":
        stages = nn.Sequential(
            _ResNetBasicBlock(24, 32, stride=2),
            _ResNetBasicBlock(32, 64, stride=2),
            _ResNetBasicBlock(64, 128, stride=2),
        )
        return _CNNVisionEncoder(stem, stages, 128, d_embed, f"{name}_ResNet")
    if key == "convnext":
        stages = nn.Sequential(
            nn.Conv2d(24, 48, kernel_size=2, stride=2),
            _ConvNeXtBlock(48),
            nn.Conv2d(48, 96, kernel_size=2, stride=2),
            _ConvNeXtBlock(96),
            nn.Conv2d(96, 128, kernel_size=2, stride=2),
            _ConvNeXtBlock(128),
        )
        return _CNNVisionEncoder(stem, stages, 128, d_embed, f"{name}_ConvNeXt")
    if key == "densenet":
        d1 = _DenseStage(24, growth_rate=16, num_layers=2)
        t1 = nn.Sequential(nn.Conv2d(d1.out_channels, 48, kernel_size=1, bias=False), nn.AvgPool2d(2))
        d2 = _DenseStage(48, growth_rate=16, num_layers=2)
        t2 = nn.Sequential(nn.Conv2d(d2.out_channels, 96, kernel_size=1, bias=False), nn.AvgPool2d(2))
        d3 = _DenseStage(96, growth_rate=16, num_layers=2)
        stages = nn.Sequential(d1, t1, d2, t2, d3)
        return _CNNVisionEncoder(stem, stages, d3.out_channels, d_embed, f"{name}_DenseNet")
    if key == "vit":
        return _ViTVisionEncoder(in_channels=in_channels, d_embed=d_embed, name=f"{name}_ViT")
    raise ConfigurationError(f"Unsupported vision backbone {backbone!r}. Valid options: {SUPPORTED_VISION_BACKBONES}")


class ConfigurableVisionClassifier(nn.Module):
    """Unified standalone image expert supporting switchable CNN and ViT backbones."""

    def __init__(
        self,
        backbone: str = "lightweight",
        in_channels: int = 1,
        d_embed: int = 128,
        classifier_hidden_dim: int = 64,
        num_classes: int = 2,
        dropout: float = 0.15,
        name: str = "VisionClassifier",
    ) -> None:
        super().__init__()
        self.backbone_name = backbone.lower().strip()
        self.in_channels = in_channels
        self.d_embed = d_embed
        self.num_classes = num_classes
        self.name = f"{name}_{self.backbone_name}"
        self.encoder = build_vision_encoder(backbone=self.backbone_name, in_channels=in_channels, d_embed=d_embed, name=name)
        self.classifier_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_embed, classifier_hidden_dim),
            nn.LayerNorm(classifier_hidden_dim),
            nn.GELU(),
            nn.Linear(classifier_hidden_dim, num_classes),
        )

    def get_target_cam_layer(self) -> nn.Module:
        """Return the final spatial convolutional stage or patch embed layer for CAM hooks."""
        if hasattr(self.encoder, "stage3"):
            return getattr(self.encoder, "stage3")
        if hasattr(self.encoder, "patch_embed"):
            return getattr(self.encoder, "patch_embed")
        return self.encoder

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract d_embed latent representation from input image tensor."""
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute classification logits and latent embedding."""
        embed = self.extract_features(x)
        logits = self.classifier_head(embed)
        return logits, embed


_KEEP = ConvBlock
