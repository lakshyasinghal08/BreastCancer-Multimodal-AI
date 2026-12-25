"""Lightweight end-to-end multimodal architecture (Phase 3.3 checkpoint compatible)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.clinical import ClinicalFNAEncoder
from src.models.ehr import TCGAEHREncoder
from src.models.genomic import GenomicMicroarrayEncoder
from src.models.histopathology import HistopathologyEncoder
from src.models.mammography import MammographyEncoder
from src.models.mri import MRIEncoder
from src.models.ultrasound import UltrasoundEncoder


class EmbeddingHarmonizer(nn.Module):
    """Maps heterogeneous modality embeddings with learnable missing tokens and type embeddings."""

    def __init__(self, num_modalities: int = 7, d_embed: int = 128) -> None:
        super().__init__()
        self.num_modalities = num_modalities
        self.d_embed = d_embed
        self.missing_tokens = nn.Parameter(torch.randn(num_modalities, d_embed) * 0.02)
        self.type_embeddings = nn.Parameter(torch.randn(num_modalities, d_embed) * 0.02)
        self.norm = nn.LayerNorm(d_embed)

    def forward(self, embeddings: List[torch.Tensor], modality_mask: torch.Tensor) -> torch.Tensor:
        batch_size = modality_mask.shape[0]
        stacked = torch.stack(embeddings, dim=1)
        mask_exp = modality_mask.unsqueeze(-1)
        missing_exp = self.missing_tokens.unsqueeze(0).expand(batch_size, -1, -1)
        type_exp = self.type_embeddings.unsqueeze(0).expand(batch_size, -1, -1)
        harmonized = (stacked * mask_exp) + (missing_exp * (1.0 - mask_exp))
        return self.norm(harmonized + type_exp)


class CrossModalAttentionFusion(nn.Module):
    """Mask-aware multi-head self-attention fusion layer with learnable importance gate."""

    def __init__(
        self,
        d_embed: int = 128,
        num_heads: int = 4,
        ffn_expansion: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_embed % num_heads != 0:
            raise ValueError(f"d_embed ({d_embed}) must be divisible by num_heads ({num_heads})")
        self.d_embed = d_embed
        self.num_heads = num_heads
        self.head_dim = d_embed // num_heads

        self.q_proj = nn.Linear(d_embed, d_embed)
        self.k_proj = nn.Linear(d_embed, d_embed)
        self.v_proj = nn.Linear(d_embed, d_embed)
        self.out_proj = nn.Linear(d_embed, d_embed)
        self.attn_norm = nn.LayerNorm(d_embed)
        self.attn_drop = nn.Dropout(dropout)

        self.ffn = nn.Sequential(
            nn.Linear(d_embed, d_embed * ffn_expansion),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_embed * ffn_expansion, d_embed),
        )
        self.ffn_norm = nn.LayerNorm(d_embed)
        self.ffn_drop = nn.Dropout(dropout)

        self.importance_gate = nn.Sequential(
            nn.Linear(d_embed, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(
        self,
        harmonized_seq: torch.Tensor,
        modality_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, num_mod, dim = harmonized_seq.shape
        q = self.q_proj(harmonized_seq).view(batch_size, num_mod, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(harmonized_seq).view(batch_size, num_mod, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(harmonized_seq).view(batch_size, num_mod, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        key_mask = (1.0 - modality_mask).unsqueeze(1).unsqueeze(2) * -1e4
        attn_probs = self.attn_drop(F.softmax(scores + key_mask, dim=-1))

        attn_out = torch.matmul(attn_probs, v).transpose(1, 2).contiguous().view(batch_size, num_mod, dim)
        h = self.attn_norm(harmonized_seq + self.attn_drop(self.out_proj(attn_out)))
        h = self.ffn_norm(h + self.ffn_drop(self.ffn(h)))

        gate_mask = (1.0 - modality_mask).unsqueeze(-1) * -1e4
        modality_weights = F.softmax(self.importance_gate(h) + gate_mask, dim=1)
        fused = torch.sum(h * modality_weights, dim=1)
        return fused, modality_weights.squeeze(-1)


class MultimodalClassifierHead(nn.Module):
    """Classification, learnable temperature scaling, and epistemic uncertainty head."""

    def __init__(self, d_embed: int = 128, num_classes: int = 2, dropout: float = 0.1) -> None:
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(d_embed, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )
        self.uncertainty_head = nn.Sequential(
            nn.Linear(d_embed, 32),
            nn.GELU(),
            nn.Linear(32, 1),
            nn.Softplus(),
        )
        self.temperature = nn.Parameter(torch.ones(1))

    def forward(self, fused_embedding: torch.Tensor) -> Dict[str, torch.Tensor]:
        logits = self.classifier(fused_embedding)
        calibrated_logits = logits / torch.clamp(self.temperature, min=0.01)
        probs = F.softmax(calibrated_logits, dim=-1)
        uncertainty = self.uncertainty_head(fused_embedding)
        return {
            "logits": logits,
            "calibrated_logits": calibrated_logits,
            "probabilities": probs,
            "uncertainty": uncertainty,
        }


class LightweightMultimodalNet(nn.Module):
    """Jointly trainable 7-modality baseline compatible with outputs/models/model_best.pt."""

    def __init__(
        self,
        d_embed: int = 128,
        num_classes: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
        genomic_in_features: int = 331,
    ) -> None:
        super().__init__()
        self.d_embed = d_embed
        self.num_classes = num_classes

        self.mammography_encoder = MammographyEncoder(in_channels=1, d_embed=d_embed)
        self.ultrasound_encoder = UltrasoundEncoder(in_channels=1, d_embed=d_embed)
        self.histopathology_encoder = HistopathologyEncoder(in_channels=3, d_embed=d_embed)
        self.mri_encoder = MRIEncoder(in_channels=1, d_embed=d_embed)
        self.clinical_encoder = ClinicalFNAEncoder(in_features=30, d_embed=d_embed, dropout=dropout)
        self.ehr_encoder = TCGAEHREncoder(in_features=16, d_embed=d_embed, dropout=dropout)
        self.genomic_encoder = GenomicMicroarrayEncoder(
            in_features=genomic_in_features, d_embed=d_embed, dropout=dropout
        )

        self.harmonizer = EmbeddingHarmonizer(num_modalities=7, d_embed=d_embed)
        self.fusion = CrossModalAttentionFusion(d_embed=d_embed, num_heads=num_heads, dropout=dropout)
        self.classifier_head = MultimodalClassifierHead(d_embed=d_embed, num_classes=num_classes, dropout=dropout)

    def extract_modality_embeddings(
        self,
        batch_tensors: Dict[str, torch.Tensor],
        modality_mask: Optional[torch.Tensor] = None,
    ) -> List[torch.Tensor]:
        modality_keys = ("mammography", "ultrasound", "histopathology", "mri", "clinical", "ehr", "genomic")
        embeddings: List[torch.Tensor] = []
        for idx, mod in enumerate(modality_keys):
            x = batch_tensors[mod]
            encoder = getattr(self, f"{mod}_encoder")
            if modality_mask is not None and mod in ("mammography", "ultrasound", "histopathology", "mri"):
                active = (modality_mask[:, idx] > 0).nonzero(as_tuple=True)[0]
                if len(active) == 0:
                    z = torch.zeros(x.shape[0], self.d_embed, device=x.device, dtype=torch.float32)
                elif len(active) == x.shape[0]:
                    z = encoder(x)
                else:
                    if len(active) == 1 and self.training:
                        encoder.eval()
                        enc_out = encoder(x[active])
                        encoder.train()
                    else:
                        enc_out = encoder(x[active])
                    z = torch.zeros(x.shape[0], self.d_embed, device=x.device, dtype=enc_out.dtype)
                    z[active] = enc_out
            else:
                z = encoder(x)
            embeddings.append(z)
        return embeddings

    def forward(
        self,
        batch_tensors: Dict[str, torch.Tensor],
        modality_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        embeddings = self.extract_modality_embeddings(batch_tensors, modality_mask)
        harmonized_seq = self.harmonizer(embeddings, modality_mask)
        fused_embedding, attention_weights = self.fusion(harmonized_seq, modality_mask)
        out = self.classifier_head(fused_embedding)
        out["harmonized_sequence"] = harmonized_seq
        out["fused_embedding"] = fused_embedding
        out["modality_attention_weights"] = attention_weights
        return out
