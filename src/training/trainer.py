"""Reusable PyTorch training loop for multimodal and unimodal breast cancer models."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.datasets.package import MODALITIES
from src.evaluation.metrics import compute_classification_metrics
from src.training.callbacks import EarlyStoppingController
from src.training.checkpoints import CheckpointManager
from src.training.losses import LossFactory
from src.training.optimization import MixedPrecisionManager, ModelEMA, OptimizerFactory, SchedulerFactory

logger = logging.getLogger("BreastCancer-Multimodal-AI")


class MultimodalTrainer:
    """Real supervised PyTorch training orchestrator configured strictly via YAML dicts."""

    def __init__(
        self,
        model: nn.Module,
        config: Dict[str, Any],
        device: torch.device,
        checkpoint_manager: Optional[CheckpointManager] = None,
    ) -> None:
        self.model = model.to(device)
        self.config = config
        self.device = device

        train_cfg = config.get("training", {})
        self.epochs = int(train_cfg.get("epochs", 20))
        self.max_grad_norm = float(train_cfg.get("gradient_clip_max_norm", 1.0))

        self.loss_fn = LossFactory.create_loss(config.get("loss", {})).to(device)
        self.optimizer = OptimizerFactory.create_optimizer(self.model, config.get("optimizer", {}))
        self.scheduler = SchedulerFactory.create_scheduler(self.optimizer, config.get("scheduler", {}))

        amp_enabled = bool(config.get("mixed_precision", {}).get("enabled", True))
        self.amp_mgr = MixedPrecisionManager(enabled=amp_enabled, device_type=device.type)

        ema_cfg = config.get("ema", {})
        self.ema = ModelEMA(self.model, decay=float(ema_cfg.get("decay", 0.999))) if ema_cfg.get("enabled", False) else None

        es_cfg = config.get("early_stopping", {})
        self.early_stopping = (
            EarlyStoppingController(
                patience=int(es_cfg.get("patience", 7)),
                min_delta=float(es_cfg.get("min_delta", 1e-4)),
                mode=str(es_cfg.get("mode", "max")),
                metric_name=str(es_cfg.get("metric_name", "roc_auc")),
            )
            if es_cfg.get("enabled", True)
            else None
        )
        self.checkpoint_manager = checkpoint_manager

    def train_epoch(self, train_loader: DataLoader) -> Dict[str, Any]:
        """Run one full training epoch with real forward, backward, and optimizer steps."""
        self.model.train()
        losses: List[float] = []
        y_true: List[int] = []
        y_prob: List[float] = []

        for batch in train_loader:
            tensors = {m: batch["tensors"][m].to(self.device) for m in MODALITIES}
            mask = batch["modality_mask"].to(self.device)
            targets = batch["targets"].to(self.device)

            self.optimizer.zero_grad()
            with self.amp_mgr.autocast():
                outputs = self.model(tensors, mask)
                logits = outputs["logits"]
                loss = self.loss_fn(logits, targets)

            self.amp_mgr.backward_and_step(loss, self.optimizer, self.model, self.max_grad_norm)
            if self.ema is not None:
                self.ema.update(self.model)

            losses.append(float(loss.item()))
            probs = F.softmax(logits.detach().float(), dim=-1)[:, 1].cpu().numpy()
            y_prob.extend(probs.tolist())
            y_true.extend(targets.cpu().numpy().tolist())

        metrics = compute_classification_metrics(np.asarray(y_true), np.asarray(y_prob))
        metrics["loss"] = float(np.mean(losses)) if losses else 0.0
        return metrics

    def validate_epoch(self, val_loader: DataLoader) -> Dict[str, Any]:
        """Evaluate model on validation split with gradients disabled."""
        self.model.eval()
        losses: List[float] = []
        y_true: List[int] = []
        y_prob: List[float] = []

        with torch.no_grad():
            for batch in val_loader:
                tensors = {m: batch["tensors"][m].to(self.device) for m in MODALITIES}
                mask = batch["modality_mask"].to(self.device)
                targets = batch["targets"].to(self.device)

                with self.amp_mgr.autocast():
                    outputs = self.model(tensors, mask)
                    logits = outputs["logits"]
                    loss = self.loss_fn(logits, targets)

                losses.append(float(loss.item()))
                probs = F.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
                y_prob.extend(probs.tolist())
                y_true.extend(targets.cpu().numpy().tolist())

        metrics = compute_classification_metrics(np.asarray(y_true), np.asarray(y_prob))
        metrics["loss"] = float(np.mean(losses)) if losses else 0.0
        return metrics

    def fit(self, train_loader: DataLoader, val_loader: DataLoader) -> List[Dict[str, Any]]:
        """Execute multi-epoch training loop with LR scheduling, checkpointing, and early stopping."""
        history: List[Dict[str, Any]] = []
        for epoch in range(1, self.epochs + 1):
            t0 = time.perf_counter()
            tr = self.train_epoch(train_loader)
            va = self.validate_epoch(val_loader)

            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(va["loss"])
            else:
                self.scheduler.step()

            monitor_metric = self.early_stopping.metric_name if self.early_stopping else "roc_auc"
            is_best = self.early_stopping.step(va[monitor_metric]) if self.early_stopping else False

            if self.checkpoint_manager is not None:
                self.checkpoint_manager.save_checkpoint(
                    model=self.model,
                    optimizer=self.optimizer,
                    scheduler=self.scheduler,
                    scaler=self.amp_mgr.scaler,
                    epoch=epoch,
                    global_step=epoch * len(train_loader),
                    metrics=va,
                    is_best=is_best,
                    config=self.config,
                )

            duration = time.perf_counter() - t0
            record = {
                "epoch": epoch,
                "train_loss": tr["loss"],
                "val_loss": va["loss"],
                "train_roc_auc": tr["roc_auc"],
                "val_roc_auc": va["roc_auc"],
                "val_acc": va["accuracy"],
                "val_f1": va["f1_score"],
                "epoch_duration_s": round(duration, 2),
                "is_best": is_best,
            }
            history.append(record)
            logger.info(
                "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f | val_auc=%.4f | is_best=%s",
                epoch,
                self.epochs,
                tr["loss"],
                va["loss"],
                va["roc_auc"],
                is_best,
            )

            if self.early_stopping and self.early_stopping.should_stop:
                logger.info("Early stopping triggered at epoch %d.", epoch)
                break

        return history
