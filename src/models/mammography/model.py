"""Mammography imaging expert encoder."""

from __future__ import annotations

from src.models.common import LightweightVisionClassifier, LightweightVisionEncoder


class MammographyEncoder(LightweightVisionEncoder):
    """Lightweight 1-channel CNN encoder for screening mammography."""

    def __init__(self, in_channels: int = 1, d_embed: int = 128) -> None:
        super().__init__(in_channels=in_channels, d_embed=d_embed, name="Mammography")


class MammographyClassifier(LightweightVisionClassifier):
    """Standalone supervised mammography classification expert (logits, embedding)."""

    def __init__(
        self,
        in_channels: int = 1,
        d_embed: int = 128,
        classifier_hidden_dim: int = 64,
        num_classes: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__(
            in_channels=in_channels,
            d_embed=d_embed,
            classifier_hidden_dim=classifier_hidden_dim,
            num_classes=num_classes,
            dropout=dropout,
            name="Mammography",
        )
