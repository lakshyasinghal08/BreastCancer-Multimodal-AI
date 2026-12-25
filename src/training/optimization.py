"""Optimizers, LR schedulers, AMP manager, weight initialization, gradient diagnostics, and EMA."""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn

from src.utils.exceptions import ConfigurationError


class OptimizerFactory:
    """Constructs layered parameter groups and PyTorch optimizers from configuration."""

    @staticmethod
    def build_parameter_groups(
        model: nn.Module,
        base_lr: float = 1e-3,
        weight_decay: float = 1e-4,
        encoder_lr_ratio: float = 0.5,
        head_lr_ratio: float = 1.5,
        no_decay_bias_norm: bool = True,
    ) -> List[Dict[str, Any]]:
        groups: Dict[str, Dict[str, Any]] = {
            "encoder_decay": {"params": [], "lr": base_lr * encoder_lr_ratio, "weight_decay": weight_decay},
            "encoder_nodecay": {"params": [], "lr": base_lr * encoder_lr_ratio, "weight_decay": 0.0},
            "fusion_decay": {"params": [], "lr": base_lr, "weight_decay": weight_decay},
            "fusion_nodecay": {"params": [], "lr": base_lr, "weight_decay": 0.0},
            "head_decay": {"params": [], "lr": base_lr * head_lr_ratio, "weight_decay": weight_decay},
            "head_nodecay": {"params": [], "lr": base_lr * head_lr_ratio, "weight_decay": 0.0},
        }
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            is_no_decay = no_decay_bias_norm and (
                name.endswith(".bias") or "norm" in name.lower() or "bn" in name.lower()
            )
            if any(k in name for k in ("encoder", "conv", "stem", "block")):
                tier = "encoder"
            elif any(k in name for k in ("classifier", "head", "temperature", "uncertainty")):
                tier = "head"
            else:
                tier = "fusion"
            groups[f"{tier}_{'nodecay' if is_no_decay else 'decay'}"]["params"].append(param)

        return [g for g in groups.values() if g["params"]]

    @staticmethod
    def create_optimizer(model: nn.Module, config: Dict[str, Any]) -> torch.optim.Optimizer:
        opt_type = str(config.get("optimizer_type", "AdamW")).lower()
        base_lr = float(config.get("lr", 1e-3))
        weight_decay = float(config.get("weight_decay", 1e-4))
        use_param_groups = bool(config.get("use_param_groups", True))

        if use_param_groups:
            params: Any = OptimizerFactory.build_parameter_groups(
                model=model,
                base_lr=base_lr,
                weight_decay=weight_decay,
                encoder_lr_ratio=float(config.get("encoder_lr_ratio", 0.5)),
                head_lr_ratio=float(config.get("head_lr_ratio", 1.5)),
                no_decay_bias_norm=bool(config.get("no_decay_bias_norm", True)),
            )
        else:
            params = [p for p in model.parameters() if p.requires_grad]

        raw_betas = list(config.get("betas", (0.9, 0.999)))
        betas: Tuple[float, float] = (float(raw_betas[0]), float(raw_betas[1]))
        eps = float(config.get("eps", 1e-8))

        if opt_type == "adamw":
            return torch.optim.AdamW(params, lr=base_lr, betas=betas, eps=eps, weight_decay=weight_decay)
        if opt_type == "adam":
            return torch.optim.Adam(params, lr=base_lr, betas=betas, eps=eps, weight_decay=weight_decay)
        if opt_type == "sgd":
            return torch.optim.SGD(
                params,
                lr=base_lr,
                momentum=float(config.get("momentum", 0.9)),
                weight_decay=weight_decay,
                nesterov=bool(config.get("nesterov", True)),
            )
        if opt_type == "radam":
            return torch.optim.RAdam(params, lr=base_lr, betas=betas, eps=eps, weight_decay=weight_decay)
        raise ConfigurationError(f"Unsupported optimizer_type: {opt_type!r}")


class WarmupCosineScheduler(torch.optim.lr_scheduler._LRScheduler):
    """Linear warmup followed by cosine annealing learning rate schedule."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int = 2,
        total_steps: int = 20,
        min_lr: float = 1e-6,
        last_epoch: int = -1,
    ) -> None:
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> List[float]:
        step = self.last_epoch
        if step < self.warmup_steps:
            alpha = float(step + 1) / float(max(1, self.warmup_steps))
            return [base_lr * alpha for base_lr in self.base_lrs]
        progress = float(step - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps))
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return [self.min_lr + (base_lr - self.min_lr) * cosine_decay for base_lr in self.base_lrs]


class SchedulerFactory:
    """Instantiates PyTorch LR schedulers from YAML scheduler configuration."""

    @staticmethod
    def create_scheduler(optimizer: torch.optim.Optimizer, config: Dict[str, Any]) -> Any:
        sched_type = str(config.get("scheduler_type", "warmup_cosine")).lower()
        if sched_type == "warmup_cosine":
            return WarmupCosineScheduler(
                optimizer,
                warmup_steps=int(config.get("warmup_steps", 2)),
                total_steps=int(config.get("total_steps", 20)),
                min_lr=float(config.get("min_lr", 1e-6)),
            )
        if sched_type == "cosineannealinglr":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=int(config.get("T_max", config.get("total_steps", 50))),
                eta_min=float(config.get("min_lr", 1e-6)),
            )
        if sched_type == "reducelronplateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode=str(config.get("mode", "min")),
                factor=float(config.get("factor", 0.5)),
                patience=int(config.get("patience", 5)),
                min_lr=float(config.get("min_lr", 1e-6)),
            )
        if sched_type == "steplr":
            return torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=int(config.get("step_size", 10)),
                gamma=float(config.get("gamma", 0.5)),
            )
        if sched_type == "onecyclelr":
            return torch.optim.lr_scheduler.OneCycleLR(
                optimizer,
                max_lr=float(config.get("max_lr", 1e-3)),
                total_steps=max(1, int(config.get("total_steps", 20))),
            )
        raise ConfigurationError(f"Unsupported scheduler_type: {sched_type!r}")


class MixedPrecisionManager:
    """Coordinates CUDA GradScaler / autocast across CPU and GPU runs."""

    def __init__(self, enabled: bool = True, device_type: str = "cpu") -> None:
        self.device_type = device_type if device_type in ("cuda", "cpu") else "cpu"
        self.cuda_amp = enabled and self.device_type == "cuda" and torch.cuda.is_available()
        self.scaler = torch.amp.GradScaler("cuda") if self.cuda_amp else None

    def autocast(self) -> Any:
        if self.cuda_amp:
            return torch.amp.autocast("cuda")
        return nullcontext()

    def backward_and_step(
        self,
        loss: torch.Tensor,
        optimizer: torch.optim.Optimizer,
        model: nn.Module,
        max_grad_norm: float = 1.0,
    ) -> Dict[str, Any]:
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm))
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm))
            optimizer.step()
        return {"grad_norm": grad_norm}


class GradientDiagnostics:
    """Monitors gradient norm health and detects NaN/Inf instability."""

    @staticmethod
    def inspect(model: nn.Module) -> Dict[str, Any]:
        total_sq = 0.0
        nan_detected = False
        inf_detected = False
        active_tensors = 0

        for param in model.parameters():
            if param.grad is None:
                continue
            grad = param.grad.detach()
            if torch.isnan(grad).any():
                nan_detected = True
            if torch.isinf(grad).any():
                inf_detected = True
            total_sq += float(grad.float().norm(2).item() ** 2)
            active_tensors += 1

        global_norm = math.sqrt(total_sq)
        status = "CRITICAL_NUMERICAL_INSTABILITY" if (nan_detected or inf_detected) else "HEALTHY"
        return {
            "global_grad_norm": round(global_norm, 6),
            "active_grad_tensors": active_tensors,
            "nan_detected": nan_detected,
            "inf_detected": inf_detected,
            "status": status,
        }


class WeightInitializer:
    """Applies reproducible layer initialization schemes."""

    @staticmethod
    def apply_initialization(model: nn.Module, scheme: str = "composite", seed: int = 42) -> None:
        torch.manual_seed(seed)
        sch = scheme.lower()
        for mod in model.modules():
            if isinstance(mod, (nn.Conv2d, nn.Conv1d)):
                if sch in ("kaiming_normal", "composite"):
                    nn.init.kaiming_normal_(mod.weight, mode="fan_out", nonlinearity="relu")
                elif sch == "xavier_uniform":
                    nn.init.xavier_uniform_(mod.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Linear):
                if sch in ("xavier_uniform", "composite"):
                    nn.init.xavier_uniform_(mod.weight)
                elif sch == "kaiming_normal":
                    nn.init.kaiming_normal_(mod.weight, mode="fan_in", nonlinearity="relu")
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, (nn.BatchNorm2d, nn.BatchNorm1d, nn.LayerNorm)):
                if mod.weight is not None:
                    nn.init.ones_(mod.weight)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)


class ModelEMA:
    """Exponential Moving Average tracker over trainable parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {
            name: param.data.clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    def update(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self.shadow[name].mul_(self.decay).add_(param.data, alpha=1.0 - self.decay)

    def apply_shadow(self, model: nn.Module) -> None:
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                param.data.copy_(self.shadow[name])
