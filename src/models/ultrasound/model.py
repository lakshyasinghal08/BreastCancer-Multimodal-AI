"""Ultrasound imaging expert encoder."""

from __future__ import annotations

from src.models.common import LightweightVisionClassifier, LightweightVisionEncoder


class UltrasoundEncoder(LightweightVisionEncoder):
    """Lightweight 1-channel CNN encoder for B-mode breast ultrasound."""

    def __init__(self, in_channels: int = 1, d_embed: int = 128) -> None:
        super().__init__(in_channels=in_channels, d_embed=d_embed, name="Ultrasound")


class UltrasoundClassifier(LightweightVisionClassifier):
    """Standalone supervised breast ultrasound classification expert (logits, embedding)."""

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
            name="Ultrasound",
        )
