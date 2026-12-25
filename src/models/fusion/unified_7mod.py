"""Unified 7-modality shared projection, masked adaptive gated attention fusion, and task-specific heads."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.ehr import TCGAEHREncoder
from src.models.fusion.baselines import apply_modality_dropout
from src.models.genomic import GenomicMicroarrayEncoder


class MaskedAdaptiveGatedAttention(nn.Module):
    """Computes e_k = v^T tanh(W_g z_k + b_g) with -inf masking and weighted sum fusion."""

    def __init__(self, d_embed: int = 128, attn_dim: int = 64, dropout: float = 0.15) -> None:
        super().__init__()
        self.W_g = nn.Linear(d_embed, attn_dim, bias=True)
        self.dropout = nn.Dropout(dropout)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(
        self,
        z_tokens: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (z_fused, weights) where weights[:, k] == 0.0 identically whenever active_mask[:, k] is False."""
        mask_bool = active_mask.bool()
        if not bool(mask_bool.all(dim=-1).any()):
            # Defensive guard: ensure every sample has at least 1 active slot
            if not bool(mask_bool.any(dim=-1).all()):
                raise ValueError("Every sample must have at least one active modality in active_mask.")

        hidden = torch.tanh(self.W_g(z_tokens))
        scores = self.v(self.dropout(hidden)).squeeze(-1)  # (B, K)
        masked_scores = scores.masked_fill(~mask_bool, float("-inf"))
        weights = torch.softmax(masked_scores, dim=-1) * mask_bool.float()
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        z_fused = torch.sum(weights.unsqueeze(-1) * z_tokens, dim=1)
        return z_fused, weights


class Unified7ModalityFusionNet(nn.Module):
    """Shared latent projection + stochastic Modality Dropout + Masked Gated Attention + 3 task heads."""

    MODALITIES: Tuple[str, ...] = (
        "mammography",
        "ultrasound",
        "histopathology",
        "mri",
        "clinical",
        "ehr",
        "genomic",
    )

    def __init__(
        self,
        d_embed: int = 128,
        attn_dim: int = 64,
        dropout: float = 0.25,
        modality_dropout_prob: float = 0.25,
        ehr_in_features: Optional[int] = None,
        rna_in_features: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.d_embed = d_embed
        self.modality_dropout_prob = float(modality_dropout_prob)

        # Shared latent projection into LayerNorm -> R^128 + modality identity embedding
        self.pre_norm = nn.LayerNorm(d_embed)
        self.shared_linear = nn.Linear(d_embed, d_embed)
        self.post_norm = nn.LayerNorm(d_embed)
        self.modality_embed = nn.Parameter(torch.randn(1, 7, d_embed) * 0.02)

        self.gated_attention = MaskedAdaptiveGatedAttention(
            d_embed=d_embed,
            attn_dim=attn_dim,
            dropout=dropout,
        )

        # Optional lightweight trainable TCGA tabular adapters (never instantiates 14.11M GSE45827)
        self.ehr_adapter: Optional[TCGAEHREncoder] = (
            TCGAEHREncoder(in_features=int(ehr_in_features), d_embed=d_embed, dropout=0.15)
            if ehr_in_features is not None
            else None
        )
        self.rna_adapter: Optional[GenomicMicroarrayEncoder] = (
            GenomicMicroarrayEncoder(in_features=int(rna_in_features), d_embed=d_embed, dropout=0.20)
            if rna_in_features is not None
            else None
        )

        def _make_head() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(d_embed, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(64, 2),
            )

        # Three completely decoupled clinical heads preventing cross-cohort origin shortcuts
        self.head_diagnosis = _make_head()
        self.head_t_stage = _make_head()
        self.head_survival = _make_head()

    def project_tokens(self, tokens_7: torch.Tensor, active_mask: torch.Tensor) -> torch.Tensor:
        """Project active (B, 7, 128) tokens into shared LayerNorm -> R^128 space with absent slots zeroed."""
        normed = self.pre_norm(tokens_7)
        projected = self.post_norm(self.shared_linear(normed) + self.modality_embed)
        return projected * active_mask.float().unsqueeze(-1)

    def forward(
        self,
        tokens_7: torch.Tensor,
        modality_mask: torch.Tensor,
        task_type: str = "t_stage",
        raw_ehr: Optional[torch.Tensor] = None,
        raw_rna: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass over 7-modality latent tokens with task-specific classification head."""
        toks = tokens_7.clone()
        if raw_ehr is not None and self.ehr_adapter is not None:
            toks[:, 5, :] = self.ehr_adapter(raw_ehr)
        if raw_rna is not None and self.rna_adapter is not None:
            toks[:, 6, :] = self.rna_adapter(raw_rna)

        active_mask = apply_modality_dropout(
            modality_mask,
            drop_prob=self.modality_dropout_prob,
            training=self.training,
        )
        z_tokens = self.project_tokens(toks, active_mask)
        z_fused, weights = self.gated_attention(z_tokens, active_mask)

        t_key = task_type.lower().strip()
        if t_key == "diagnosis":
            logits = self.head_diagnosis(z_fused)
        elif t_key == "t_stage":
            logits = self.head_t_stage(z_fused)
        elif t_key == "survival":
            logits = self.head_survival(z_fused)
        else:
            raise ValueError(f"Unknown task_type: {task_type!r}. Expected 'diagnosis', 't_stage', or 'survival'.")

        probs = F.softmax(logits, dim=-1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
        return {
            "logits": logits,
            "probabilities": probs,
            "confidence_weights": weights,
            "z_fused": z_fused,
            "effective_mask": active_mask,
            "predictive_entropy": entropy,
        }
