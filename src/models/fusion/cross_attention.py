"""Dynamic mask-aware cross-attention multimodal fusion network."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.clinical import ClinicalDiagnosticMLP
from src.models.ehr import EHRExpertMLP
from src.models.fusion.baselines import apply_modality_dropout
from src.models.genomic import GenomicExpertNetwork, GenomicMicroarrayEncoder
from src.models.histopathology import HistopathologyClassifier
from src.models.mammography import MammographyClassifier
from src.models.mri import MRIClassifier
from src.models.ultrasound import UltrasoundClassifier
from src.utils.paths import resolve_project_path

logger = logging.getLogger("BreastCancer-Multimodal-AI")


class FrozenExpertManager(nn.Module):
    """Loads, freezes, and runs feature extraction across all 7 modality experts."""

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
        models_dir: Union[str, Path] = "outputs/checkpoints/phase3",
        load_pretrained: bool = True,
        freeze: bool = True,
        ehr_in_features: int = 33,
        rna_cnv_in_features: int = 331,
        active_modalities: Optional[Tuple[str, ...]] = None,
    ) -> None:
        super().__init__()
        self.models_dir = resolve_project_path(models_dir)
        self.ehr_in_features = int(ehr_in_features)
        self.rna_cnv_in_features = int(rna_cnv_in_features)
        builders = {
            "mammography": lambda: MammographyClassifier(in_channels=1, d_embed=128),
            "ultrasound": lambda: UltrasoundClassifier(in_channels=1, d_embed=128),
            "histopathology": lambda: HistopathologyClassifier(in_channels=3, d_embed=128),
            "mri": lambda: MRIClassifier(in_channels=1, d_embed=128),
            "clinical": lambda: ClinicalDiagnosticMLP(in_features=30, d_embed=128),
            "ehr": lambda: EHRExpertMLP(in_features=self.ehr_in_features, d_embed=128),
            "genomic": lambda: GenomicExpertNetwork(in_features=54675, latent_dim=128),
            "rna_cnv": lambda: GenomicMicroarrayEncoder(in_features=self.rna_cnv_in_features, d_embed=128),
        }
        selected = tuple(active_modalities) if active_modalities is not None else tuple(builders.keys())
        self.active_modalities = selected
        self.experts = nn.ModuleDict({k: builders[k]() for k in selected if k in builders})

        if load_pretrained:
            self._load_checkpoints()
        if freeze:
            self.freeze_all()

    def _load_checkpoints(self) -> None:
        for mod in self.experts:
            ckpt_path = self.models_dir / mod / "best_model.pt"
            if not ckpt_path.exists():
                if mod != "rna_cnv":
                    logger.warning("Pretrained expert checkpoint absent for %s at %s", mod, ckpt_path)
                continue
            try:
                sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            except Exception:
                sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            if isinstance(sd, dict) and "model_state_dict" in sd:
                sd = sd["model_state_dict"]
            elif isinstance(sd, dict) and "state_dict" in sd:
                sd = sd["state_dict"]
            try:
                self.experts[mod].load_state_dict(sd, strict=True)
            except RuntimeError as exc:
                logger.warning("Falling back to non-strict checkpoint load for %s: %s", mod, exc)
                self.experts[mod].load_state_dict(sd, strict=False)

    def freeze_all(self) -> None:
        """Freeze all expert weights so only fusion parameters update."""
        for mod in self.experts:
            self.experts[mod].eval()
            for param in self.experts[mod].parameters():
                param.requires_grad = False

    def forward(
        self,
        batch_data: Dict[str, torch.Tensor],
        modality_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = modality_mask.shape[0]
        dev = modality_mask.device
        tokens = torch.zeros(batch_size, len(self.MODALITIES), 128, device=dev, dtype=torch.float32)

        for idx, mod in enumerate(self.MODALITIES):
            present_indices = modality_mask[:, idx].nonzero(as_tuple=True)[0]
            if len(present_indices) == 0:
                continue
            data_key = mod
            if mod == "genomic" and "genomic" not in batch_data and "rna_cnv" in batch_data:
                data_key = "rna_cnv"
            if data_key not in batch_data:
                continue
            inp = batch_data[data_key]
            inp_sub = inp[present_indices] if inp.shape[0] == batch_size else inp

            if mod == "genomic" and inp_sub.shape[-1] == self.rna_cnv_in_features and "rna_cnv" in self.experts:
                expert = self.experts["rna_cnv"]
            elif mod in self.experts:
                expert = self.experts[mod]
            else:
                continue
            if mod == "genomic" and "genomic" in self.experts and expert is self.experts["genomic"]:
                if inp_sub.shape[-1] < 54675:
                    inp_sub = F.pad(inp_sub, (0, 54675 - inp_sub.shape[-1]))
                elif inp_sub.shape[-1] > 54675:
                    inp_sub = inp_sub[:, :54675]
            elif mod == "clinical" and inp_sub.shape[-1] < 30:
                inp_sub = F.pad(inp_sub, (0, 30 - inp_sub.shape[-1]))
            elif mod == "ehr":
                if inp_sub.shape[-1] < self.ehr_in_features:
                    inp_sub = F.pad(inp_sub, (0, self.ehr_in_features - inp_sub.shape[-1]))
                elif inp_sub.shape[-1] > self.ehr_in_features:
                    inp_sub = inp_sub[:, : self.ehr_in_features]

            with torch.no_grad():
                extract_fn = getattr(expert, "extract_features", None)
                if extract_fn is not None:
                    z = extract_fn(inp_sub)
                else:
                    out = expert(inp_sub)
                    z = out[-1] if isinstance(out, tuple) else out
            tokens[present_indices, idx, :] = z

        return tokens, modality_mask


class ModalityTokenEmbedding(nn.Module):
    """Adds modality identity embeddings and prepends a learnable [CLS] token."""

    def __init__(self, num_modalities: int = 7, d_embed: int = 128, dropout: float = 0.15) -> None:
        super().__init__()
        self.modality_id_embed = nn.Parameter(torch.randn(1, num_modalities, d_embed) * 0.02)
        self.modality_pos_embed = nn.Parameter(torch.randn(1, num_modalities, d_embed) * 0.02)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_embed) * 0.02)
        self.layer_norm = nn.LayerNorm(d_embed)
        self.dropout = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor, modality_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = tokens.shape[0]
        enriched = tokens + self.modality_id_embed + self.modality_pos_embed
        cls_expanded = self.cls_token.expand(batch_size, -1, -1)
        seq_tokens = self.dropout(self.layer_norm(torch.cat([cls_expanded, enriched], dim=1)))

        cls_mask = torch.ones(batch_size, 1, device=modality_mask.device, dtype=torch.bool)
        seq_mask = torch.cat([cls_mask, modality_mask.bool()], dim=1)
        return seq_tokens, seq_mask


class ModalityConfidenceWeighting(nn.Module):
    """Learns mask-aware modality attention gating over observed clinical streams."""

    def __init__(self, d_embed: int = 128, num_modalities: int = 7, dropout: float = 0.15) -> None:
        super().__init__()
        self.scoring_net = nn.Sequential(
            nn.Linear(d_embed, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )
        self.gate_scale = nn.Parameter(torch.ones(1, num_modalities, 1))

    def forward(
        self,
        modality_tokens: torch.Tensor,
        modality_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mask_bool = modality_mask.bool()
        raw_scores = self.scoring_net(modality_tokens).squeeze(-1)
        masked_scores = raw_scores.masked_fill(~mask_bool, -1e9)
        confidence_weights = F.softmax(masked_scores, dim=-1) * mask_bool.float()
        norm_factor = confidence_weights.sum(dim=-1, keepdim=True).clamp(min=1e-7)
        confidence_weights = confidence_weights / norm_factor
        gated_tokens = modality_tokens * (1.0 + torch.tanh(self.gate_scale * confidence_weights.unsqueeze(-1)))
        return gated_tokens, confidence_weights


class CrossAttentionFusionBlock(nn.Module):
    """Pre-norm Multi-Head Attention + FFN transformer block with key padding masking."""

    def __init__(self, d_embed: int = 128, num_heads: int = 4, d_ff: int = 256, dropout: float = 0.15) -> None:
        super().__init__()
        self.mha = nn.MultiheadAttention(embed_dim=d_embed, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_embed)
        self.drop1 = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(d_embed, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_embed),
        )
        self.norm2 = nn.LayerNorm(d_embed)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        norm_x = self.norm1(x)
        attn_out, attn_weights = self.mha(
            query=norm_x,
            key=norm_x,
            value=norm_x,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=False,
        )
        x = x + self.drop1(attn_out)
        x = x + self.drop2(self.ffn(self.norm2(x)))
        return x, attn_weights


class CrossAttentionFusionTransformer(nn.Module):
    """Stack of dynamic mask-aware cross-attention transformer blocks."""

    def __init__(
        self,
        num_layers: int = 2,
        d_embed: int = 128,
        num_heads: int = 4,
        d_ff: int = 256,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                CrossAttentionFusionBlock(d_embed=d_embed, num_heads=num_heads, d_ff=d_ff, dropout=dropout)
                for _ in range(num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_embed)

    def forward(self, seq_tokens: torch.Tensor, seq_mask: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        key_padding_mask = ~seq_mask.bool()
        x = seq_tokens
        attn_weights_list: List[torch.Tensor] = []
        for layer in self.layers:
            x, attn_w = layer(x, key_padding_mask)
            attn_weights_list.append(attn_w)
        return self.final_norm(x), attn_weights_list


class MultimodalFusionClassifier(nn.Module):
    """Dual diagnostic and molecular-subtype classification head over fused latents."""

    def __init__(
        self,
        d_embed: int = 128,
        num_classes: int = 2,
        num_subtypes: int = 6,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.fusion_pooler = nn.Sequential(
            nn.Linear(d_embed * 2, d_embed),
            nn.LayerNorm(d_embed),
            nn.GELU(),
        )
        self.diagnostic_head = nn.Sequential(
            nn.Linear(d_embed, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )
        self.subtype_head = nn.Sequential(
            nn.Linear(d_embed, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_subtypes),
        )

    def forward(self, fused_tokens: torch.Tensor, confidence_weights: torch.Tensor) -> Dict[str, torch.Tensor]:
        cls_token = fused_tokens[:, 0, :]
        modality_tokens = fused_tokens[:, 1:, :]
        pooled_modalities = torch.sum(modality_tokens * confidence_weights.unsqueeze(-1), dim=1)
        fused_embedding = self.fusion_pooler(torch.cat([cls_token, pooled_modalities], dim=-1))

        logits = self.diagnostic_head(fused_embedding)
        probabilities = F.softmax(logits, dim=-1)
        subtype_logits = self.subtype_head(fused_embedding)
        confidence_scores = torch.max(probabilities, dim=-1)[0]
        predictive_entropy = -torch.sum(probabilities * torch.log(probabilities + 1e-8), dim=-1)

        return {
            "logits": logits,
            "probabilities": probabilities,
            "subtype_logits": subtype_logits,
            "confidence_scores": confidence_scores,
            "predictive_entropy": predictive_entropy,
            "fused_embedding": fused_embedding,
        }


class BreastCancerMultimodalFusionNetwork(nn.Module):
    """End-to-end 7-modality framework coupling frozen experts with dynamic cross-attention fusion."""

    def __init__(
        self,
        models_dir: Union[str, Path] = "outputs/checkpoints/phase3",
        d_embed: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        d_ff: int = 256,
        num_classes: int = 2,
        num_subtypes: int = 6,
        dropout: float = 0.15,
        load_pretrained_experts: bool = True,
        num_modalities: int = 7,
        modality_dropout_prob: float = 0.0,
        include_expert_manager: Optional[bool] = None,
    ) -> None:
        super().__init__()
        self.d_embed = d_embed
        self.num_modalities = int(num_modalities)
        self.modality_dropout_prob = float(modality_dropout_prob)
        use_experts = (self.num_modalities == 7) if include_expert_manager is None else bool(include_expert_manager)
        self.expert_manager: Optional[FrozenExpertManager] = (
            FrozenExpertManager(
                models_dir=models_dir,
                load_pretrained=load_pretrained_experts,
                freeze=True,
            )
            if use_experts
            else None
        )
        self.token_embedding = ModalityTokenEmbedding(
            num_modalities=self.num_modalities, d_embed=d_embed, dropout=dropout
        )
        self.confidence_weighting = ModalityConfidenceWeighting(
            d_embed=d_embed, num_modalities=self.num_modalities, dropout=dropout
        )
        self.fusion_transformer = CrossAttentionFusionTransformer(
            num_layers=num_layers,
            d_embed=d_embed,
            num_heads=num_heads,
            d_ff=d_ff,
            dropout=dropout,
        )
        self.classifier = MultimodalFusionClassifier(
            d_embed=d_embed,
            num_classes=num_classes,
            num_subtypes=num_subtypes,
            dropout=dropout,
        )

    def forward(
        self,
        batch_data: Dict[str, torch.Tensor],
        modality_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        if modality_mask is None:
            first_tensor = next(iter(batch_data.values()))
            batch_size = first_tensor.shape[0]
            dev = first_tensor.device
            modality_mask = torch.zeros(batch_size, 7, dtype=torch.bool, device=dev)
            for idx, mod in enumerate(FrozenExpertManager.MODALITIES):
                if mod in batch_data:
                    modality_mask[:, idx] = True

        if self.expert_manager is None:
            raise RuntimeError(
                "FrozenExpertManager was detached (latent-only mode). Call forward_from_latent(tokens, mask)."
            )
        raw_tokens, mask = self.expert_manager(batch_data, modality_mask)
        out = self.forward_from_latent(raw_tokens, mask)
        out["raw_tokens"] = raw_tokens
        return out

    def forward_from_latent(self, raw_tokens: torch.Tensor, modality_mask: torch.Tensor) -> Dict[str, Any]:
        """Run fusion layers directly over pre-extracted (B, K, 128) latent embeddings."""
        active_mask = apply_modality_dropout(
            modality_mask,
            drop_prob=self.modality_dropout_prob,
            training=self.training,
        )
        zeroed_tokens = raw_tokens * active_mask.float().unsqueeze(-1)
        gated_tokens, conf_weights = self.confidence_weighting(zeroed_tokens, active_mask)
        seq_tokens, seq_mask = self.token_embedding(gated_tokens, active_mask)
        fused_tokens, attn_weights_list = self.fusion_transformer(seq_tokens, seq_mask)
        out: Dict[str, Any] = dict(self.classifier(fused_tokens, conf_weights))
        out["gated_tokens"] = gated_tokens
        out["confidence_weights"] = conf_weights
        out["effective_mask"] = active_mask
        out["attn_weights"] = attn_weights_list
        return out


class MultimodalLatentFusionJITWrapper(nn.Module):
    """Tensor-in, tensor-out wrapper for TorchScript and ONNX export of the fusion core."""

    def __init__(self, fusion_net: BreastCancerMultimodalFusionNetwork) -> None:
        super().__init__()
        self.token_emb = fusion_net.token_embedding
        self.conf_w = fusion_net.confidence_weighting
        self.transformer = fusion_net.fusion_transformer
        self.classifier = fusion_net.classifier

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        gated, cw = self.conf_w(tokens, mask)
        seq, seq_m = self.token_emb(gated, mask)
        fused, _ = self.transformer(seq, seq_m)
        out = self.classifier(fused, cw)
        return out["logits"], out["fused_embedding"]
