"""Loss function implementations and LossFactory for class-imbalanced medical tasks."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.exceptions import ConfigurationError


class FocalLoss(nn.Module):
    """Focal loss for imbalanced binary or two-class classification."""

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        reduction: str = "mean",
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.dim() == 2 and logits.size(1) == 2:
            probs = F.softmax(logits, dim=-1)
            t_float = targets.float()
            p_t = probs[:, 1] * t_float + probs[:, 0] * (1.0 - t_float)
            alpha_t = self.alpha * t_float + (1.0 - self.alpha) * (1.0 - t_float)
            loss = -alpha_t * torch.pow((1.0 - p_t).clamp(min=0.0), self.gamma) * torch.log(
                p_t.clamp(min=self.eps)
            )
        else:
            t_flat = targets.float().view(-1)
            bce = F.binary_cross_entropy_with_logits(logits.view(-1), t_flat, reduction="none")
            p_t = torch.exp(-bce)
            alpha_t = self.alpha * t_flat + (1.0 - self.alpha) * (1.0 - t_flat)
            loss = alpha_t * torch.pow((1.0 - p_t).clamp(min=0.0), self.gamma) * bce

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class ClassBalancedLoss(nn.Module):
    """Class-balanced focal cross-entropy weighted by effective sample counts."""

    class_weights: torch.Tensor

    def __init__(
        self,
        samples_per_class: List[int],
        beta: float = 0.999,
        gamma: float = 2.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.beta = beta
        self.gamma = gamma
        self.reduction = reduction

        effective_num = 1.0 - np.power(beta, samples_per_class)
        weights = (1.0 - beta) / np.array(effective_num, dtype=np.float32)
        weights = weights / np.sum(weights) * len(samples_per_class)
        self.register_buffer("class_weights", torch.tensor(weights, dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=-1)
        targets_long = targets.long()
        p_t = probs.gather(1, targets_long.unsqueeze(1)).squeeze(1)
        weights = self.class_weights[targets_long]
        focal_term = torch.pow((1.0 - p_t).clamp(min=0.0), self.gamma)
        ce = F.cross_entropy(logits, targets_long, reduction="none")
        loss = weights * focal_term * ce
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class LabelSmoothingCrossEntropy(nn.Module):
    """Cross-entropy with label smoothing regularization."""

    def __init__(self, smoothing: float = 0.05, reduction: str = "mean") -> None:
        super().__init__()
        self.smoothing = smoothing
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        num_classes = logits.size(-1)
        log_probs = F.log_softmax(logits, dim=-1)
        one_hot = torch.zeros_like(logits).scatter_(1, targets.long().unsqueeze(1), 1.0)
        smooth_targets = (1.0 - self.smoothing) * one_hot + self.smoothing / num_classes
        loss = (-smooth_targets * log_probs).sum(dim=-1)
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class WeightedBCELoss(nn.Module):
    """Positive-weighted cross-entropy or BCE loss."""

    class_weights: torch.Tensor

    def __init__(self, pos_weight: float = 1.5, reduction: str = "mean") -> None:
        super().__init__()
        self.register_buffer("class_weights", torch.tensor([1.0, float(pos_weight)], dtype=torch.float32))
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(
            logits,
            targets.long(),
            weight=self.class_weights,
            reduction=self.reduction,
        )


class LossFactory:
    """Factory creating PyTorch loss functions from YAML loss configuration."""

    @staticmethod
    def create_loss(loss_config: Dict[str, Any]) -> nn.Module:
        loss_type = str(loss_config.get("loss_type", "label_smoothing")).lower()
        if loss_type == "label_smoothing":
            return LabelSmoothingCrossEntropy(smoothing=float(loss_config.get("smoothing", 0.05)))
        if loss_type == "focal":
            return FocalLoss(
                alpha=float(loss_config.get("focal_alpha", 0.25)),
                gamma=float(loss_config.get("focal_gamma", 2.0)),
            )
        if loss_type == "class_balanced":
            counts = list(loss_config.get("samples_per_class", [100, 100]))
            return ClassBalancedLoss(
                samples_per_class=counts,
                beta=float(loss_config.get("beta", 0.999)),
                gamma=float(loss_config.get("focal_gamma", 2.0)),
            )
        if loss_type == "weighted_bce":
            return WeightedBCELoss(pos_weight=float(loss_config.get("pos_weight", 1.5)))
        if loss_type == "cross_entropy":
            return nn.CrossEntropyLoss()
        raise ConfigurationError(f"Unsupported loss_type: {loss_type!r}")
