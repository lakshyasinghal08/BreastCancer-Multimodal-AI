"""Histopathology WSI patch expert encoder."""

from __future__ import annotations

from src.models.common import LightweightVisionClassifier, LightweightVisionEncoder


class HistopathologyEncoder(LightweightVisionEncoder):
    """Lightweight 3-channel CNN encoder for H&E histopathology patches."""

    def __init__(self, in_channels: int = 3, d_embed: int = 128) -> None:
        super().__init__(in_channels=in_channels, d_embed=d_embed, name="Histopathology")


class HistopathologyClassifier(LightweightVisionClassifier):
    """Standalone supervised H&E histopathology patch classifier (logits, embedding)."""

    def __init__(
        self,
        in_channels: int = 3,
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
            name="Histopathology",
        )
