"""Multimodal baseline fusion models and stochastic Modality Dropout utilities."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def apply_modality_dropout(
    modality_mask: torch.Tensor,
    drop_prob: float = 0.25,
    training: bool = True,
) -> torch.Tensor:
    """Randomly drop active modalities per sample while guaranteeing >= 1 modality remains active."""
    mask_bool = modality_mask.bool().clone()
    if (not training) or drop_prob <= 0.0:
        return mask_bool

    batch_size, num_mods = mask_bool.shape
    keep_draw = torch.rand((batch_size, num_mods), device=mask_bool.device) >= float(drop_prob)
    dropped = mask_bool & keep_draw

    # Restore one randomly selected originally-active modality wherever all modalities were dropped
    empty_rows = ~dropped.any(dim=1)
    if empty_rows.any():
        for row_idx in empty_rows.nonzero(as_tuple=True)[0].tolist():
            active_cols = mask_bool[row_idx].nonzero(as_tuple=True)[0]
            if len(active_cols) > 0:
                pick = int(torch.randint(0, len(active_cols), (1,), device=mask_bool.device).item())
                dropped[row_idx, int(active_cols[pick].item())] = True
    return dropped


class ConcatFusionNet(nn.Module):
    """Exp 2 baseline: Fixed concatenation fusion with zero-padded missing tokens and no dropout."""

    def __init__(
        self,
        num_modalities: int = 4,
        d_embed: int = 128,
        hidden_dim: int = 128,
        num_classes: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_modalities = num_modalities
        self.d_embed = d_embed
        self.net = nn.Sequential(
            nn.Linear(num_modalities * d_embed, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.head = nn.Linear(64, num_classes)

    def forward_from_latent(
        self,
        raw_tokens: torch.Tensor,
        modality_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Concatenate zero-padded modality embeddings blindly across fixed slot order."""
        tokens = raw_tokens
        if modality_mask is not None:
            tokens = tokens * modality_mask.float().unsqueeze(-1)
        flat = tokens.reshape(tokens.shape[0], self.num_modalities * self.d_embed)
        fused = self.net(flat)
        logits = self.head(fused)
        probs = F.softmax(logits, dim=-1)
        entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
        return {
            "logits": logits,
            "probabilities": probs,
            "confidence_scores": torch.max(probs, dim=-1)[0],
            "predictive_entropy": entropy,
            "fused_embedding": fused,
        }

    def forward(
        self,
        raw_tokens: torch.Tensor,
        modality_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        return self.forward_from_latent(raw_tokens, modality_mask)


class LateFusionEnsemble(nn.Module):
    """Exp 3 baseline: Independent per-modality heads averaged strictly across observed modalities."""

    def __init__(
        self,
        num_modalities: int = 4,
        d_embed: int = 128,
        num_classes: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_modalities = num_modalities
        self.num_classes = num_classes
        self.heads = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_embed, 64),
                    nn.LayerNorm(64),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(64, num_classes),
                )
                for _ in range(num_modalities)
            ]
        )

    def forward_from_latent(
        self,
        raw_tokens: torch.Tensor,
        modality_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute individual modality probabilities and average over active modalities only."""
        batch_size = raw_tokens.shape[0]
        dev = raw_tokens.device
        mask_f = modality_mask.float()
        per_mod_probs = torch.zeros(batch_size, self.num_modalities, self.num_classes, device=dev)
        per_mod_logits = torch.zeros(batch_size, self.num_modalities, self.num_classes, device=dev)

        for idx, head in enumerate(self.heads):
            logits_k = head(raw_tokens[:, idx, :])
            per_mod_logits[:, idx, :] = logits_k
            per_mod_probs[:, idx, :] = F.softmax(logits_k, dim=-1)

        denom = mask_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        avg_probs = torch.sum(per_mod_probs * mask_f.unsqueeze(-1), dim=1) / denom
        avg_probs = avg_probs / avg_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        avg_logits = torch.sum(per_mod_logits * mask_f.unsqueeze(-1), dim=1) / denom
        entropy = -torch.sum(avg_probs * torch.log(avg_probs + 1e-8), dim=-1)

        return {
            "logits": avg_logits,
            "probabilities": avg_probs,
            "per_modality_logits": per_mod_logits,
            "confidence_scores": torch.max(avg_probs, dim=-1)[0],
            "predictive_entropy": entropy,
            "confidence_weights": mask_f / denom,
        }

    def forward(
        self,
        raw_tokens: torch.Tensor,
        modality_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        return self.forward_from_latent(raw_tokens, modality_mask)
