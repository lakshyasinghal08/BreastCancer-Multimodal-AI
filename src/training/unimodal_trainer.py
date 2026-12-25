"""Reusable standalone training, checkpointing, resume, and evaluation for unimodal experts."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.evaluation.metrics import compute_classification_metrics
from src.models import build_unimodal_expert
from src.training.callbacks import EarlyStoppingController, ExperimentTracker
from src.training.checkpoints import CheckpointManager
from src.training.losses import LossFactory
from src.training.optimization import (
    GradientDiagnostics,
    MixedPrecisionManager,
    ModelEMA,
    OptimizerFactory,
    SchedulerFactory,
    WeightInitializer,
)
from src.training.tensorboard_logger import TensorBoardLogger
from src.utils.exceptions import CheckpointError
from src.utils.export import compute_sha256, save_json
from src.utils.paths import resolve_project_path

logger = logging.getLogger("BreastCancer-Multimodal-AI")


def _extract_batch_inputs(batch: Dict[str, Any], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Read image or tabular feature batch consistently across all 7 unimodal DataLoaders."""
    if "image" in batch:
        x = batch["image"].to(device)
    elif "features" in batch:
        x = batch["features"].to(device)
    else:
        raise KeyError("Batch dictionary must contain 'image' or 'features'.")
    y = batch["label"].to(device)
    return x, y


def _forward_logits_and_embed(model: nn.Module, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Unpack unimodal forward outputs uniformly across 2-tuple, 3-tuple, and raw tensor heads."""
    out = model(x)
    if isinstance(out, tuple):
        return out[0], out[-1]
    return out, None


def compute_inverse_frequency_weights(train_loader: DataLoader, num_classes: int = 2) -> torch.Tensor:
    """Compute normalized inverse-frequency class weights strictly from training split targets."""
    counts = np.zeros(num_classes, dtype=np.float64)
    ds = train_loader.dataset
    if hasattr(ds, "records"):
        raw_labels = np.asarray([int(r["label"]) for r in getattr(ds, "records")], dtype=np.int64)
        for cls_idx in range(num_classes):
            counts[cls_idx] = float(np.sum(raw_labels == cls_idx))
    elif hasattr(ds, "labels"):
        t_labels = getattr(ds, "labels")
        raw_labels = t_labels.detach().cpu().numpy().reshape(-1) if isinstance(t_labels, torch.Tensor) else np.asarray(t_labels).reshape(-1)
        for cls_idx in range(num_classes):
            counts[cls_idx] = float(np.sum(raw_labels == cls_idx))
    else:
        for batch in train_loader:
            labels = batch["label"].numpy().reshape(-1)
            for cls_idx in range(num_classes):
                counts[cls_idx] += float(np.sum(labels == cls_idx))
    counts = np.maximum(counts, 1.0)
    total = float(np.sum(counts))
    weights = total / (float(num_classes) * counts)
    weights = weights / np.mean(weights)
    return torch.tensor(weights, dtype=torch.float32)


class UnimodalTrainer:
    """Reusable unimodal training loop supporting resume, class weights, clipping, and checkpointing."""

    def __init__(
        self,
        modality: str,
        model: nn.Module,
        config: Dict[str, Any],
        device: torch.device,
        checkpoint_dir: Union[str, Path],
        in_features: Optional[int] = None,
        class_weights: Optional[torch.Tensor] = None,
        encoder_metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.modality = modality.lower()
        self.model = model.to(device)
        self.config = config
        self.device = device
        self.in_features = in_features
        self.encoder_metadata = encoder_metadata or {}

        uni_cfg = config.get("unimodal_training", {})
        mod_cfg = uni_cfg.get("modalities", {}).get(self.modality, {})
        train_cfg = config.get("training", {})

        self.epochs = int(mod_cfg.get("epochs", train_cfg.get("epochs", 20)))
        self.max_grad_norm = float(train_cfg.get("gradient_clip_max_norm", 1.0))
        self.grad_accum_steps = max(
            1,
            int(mod_cfg.get("gradient_accumulation_steps", uni_cfg.get("gradient_accumulation_steps", train_cfg.get("gradient_accumulation_steps", 1)))),
        )

        opt_cfg = dict(config.get("optimizer", {}))
        if "lr" in mod_cfg:
            opt_cfg["lr"] = float(mod_cfg["lr"])
        self.optimizer = OptimizerFactory.create_optimizer(self.model, opt_cfg)

        sched_cfg = dict(config.get("scheduler", {}))
        sched_cfg["scheduler_type"] = str(mod_cfg.get("scheduler_type", uni_cfg.get("scheduler_type", "CosineAnnealingLR")))
        sched_cfg["total_steps"] = self.epochs
        sched_cfg["T_max"] = self.epochs
        self.scheduler = SchedulerFactory.create_scheduler(self.optimizer, sched_cfg)

        if class_weights is not None:
            smoothing = float(config.get("loss", {}).get("smoothing", 0.05))
            self.loss_fn: nn.Module = nn.CrossEntropyLoss(
                weight=class_weights.to(device),
                label_smoothing=smoothing,
            )
        else:
            self.loss_fn = LossFactory.create_loss(config.get("loss", {})).to(device)

        amp_enabled = bool(config.get("mixed_precision", {}).get("enabled", True))
        self.amp_mgr = MixedPrecisionManager(enabled=amp_enabled, device_type=device.type)

        use_ema = bool(uni_cfg.get("use_ema", config.get("ema", {}).get("enabled", True)))
        ema_decay = float(config.get("ema", {}).get("decay", 0.999))
        self.ema: Optional[ModelEMA] = ModelEMA(self.model, decay=ema_decay) if use_ema else None

        metric_name = str(mod_cfg.get("monitor_metric", "roc_auc"))
        mode = "min" if metric_name == "val_loss" else "max"
        self.early_stopping = EarlyStoppingController(
            patience=int(mod_cfg.get("patience", config.get("early_stopping", {}).get("patience", 7))),
            min_delta=float(config.get("early_stopping", {}).get("min_delta", 1e-4)),
            mode=mode,
            metric_name=metric_name,
        )
        seed_val = int(config.get("project", {}).get("random_seed", 42))
        self.checkpoint_manager = CheckpointManager(checkpoint_dir, experiment_name=f"phase3_{self.modality}")
        self.checkpoint_meta_config: Dict[str, Any] = {
            "modality": self.modality,
            "architecture": config.get("experts", {}).get(self.modality, {}).get("architecture", type(model).__name__),
            "backbone": config.get("experts", {}).get(self.modality, {}).get("backbone", "lightweight"),
            "in_features": in_features,
            "encoder_metadata": self.encoder_metadata,
            "model_spec": config.get("experts", {}).get(self.modality, {}),
            "training_spec": mod_cfg,
            "random_seed": seed_val,
        }
        exp_dir = resolve_project_path(config.get("paths", {}).get("experiments_dir", "outputs/experiments"))
        self.tracker = ExperimentTracker(
            experiment_id=f"phase4_unimodal_{self.modality}",
            experiments_dir=exp_dir,
            config=self.checkpoint_meta_config,
            seed=seed_val,
        )
        tb_enabled = bool(uni_cfg.get("use_tensorboard", True))
        self.tb_logger = TensorBoardLogger(self.tracker.exp_dir / "tensorboard", enabled=tb_enabled)

    def maybe_resume(self, resume: bool = False) -> int:
        """Optionally resume from latest_checkpoint.pt and return starting epoch (1-indexed)."""
        latest = self.checkpoint_manager.checkpoint_dir / "latest_checkpoint.pt"
        if not resume or not latest.exists():
            return 1
        info = self.checkpoint_manager.load_checkpoint(
            filepath=latest,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.amp_mgr.scaler,
            device=self.device,
            verify_checksum=False,
            weights_only=False,
        )
        resumed_epoch = int(info.get("epoch", 0))
        prev_metrics = info.get("metrics", {})
        mon_key = self.early_stopping.metric_name
        val_key = "loss" if mon_key == "val_loss" else mon_key
        if val_key in prev_metrics:
            self.early_stopping.best_value = float(prev_metrics[val_key])
        logger.info("[%s] Resumed from epoch %d (%s)", self.modality, resumed_epoch, latest.name)
        return resumed_epoch + 1

    def _run_epoch(self, loader: DataLoader, train: bool, capture_embeddings: bool = False) -> Dict[str, Any]:
        self.model.train(train)
        losses: List[float] = []
        y_true: List[int] = []
        y_prob: List[float] = []
        emb_chunks: List[torch.Tensor] = []
        last_grad_norm = 0.0
        n_batches = max(1, len(loader))
        t_data_wait = 0.0

        if train:
            self.optimizer.zero_grad()

        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            t_fetch = time.perf_counter()
            for step_idx, batch in enumerate(loader, start=1):
                t_data_wait += time.perf_counter() - t_fetch
                x, y = _extract_batch_inputs(batch, self.device)
                with self.amp_mgr.autocast():
                    logits, embed = _forward_logits_and_embed(self.model, x)
                    raw_loss = self.loss_fn(logits, y)
                if train:
                    scaled_loss = raw_loss / float(self.grad_accum_steps)
                    if self.amp_mgr.scaler is not None:
                        self.amp_mgr.scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()

                    is_boundary = (step_idx % self.grad_accum_steps == 0) or (step_idx == n_batches)
                    if is_boundary:
                        if self.amp_mgr.scaler is not None:
                            self.amp_mgr.scaler.unscale_(self.optimizer)
                            last_grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm))
                            self.amp_mgr.scaler.step(self.optimizer)
                            self.amp_mgr.scaler.update()
                        else:
                            last_grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm))
                            self.optimizer.step()
                        self.optimizer.zero_grad()
                        if self.ema is not None:
                            self.ema.update(self.model)

                losses.append(float(raw_loss.item()))
                probs = F.softmax(logits.detach().float(), dim=-1)[:, 1].cpu().numpy()
                y_prob.extend(probs.tolist())
                y_true.extend(y.cpu().numpy().tolist())
                if capture_embeddings and embed is not None and len(emb_chunks) < 8:
                    emb_chunks.append(embed.detach().cpu())
                t_fetch = time.perf_counter()

        metrics = compute_classification_metrics(np.asarray(y_true), np.asarray(y_prob))
        metrics["loss"] = float(np.mean(losses)) if losses else 0.0
        metrics["data_load_sec"] = round(t_data_wait, 4)
        if capture_embeddings and emb_chunks:
            metrics["_embeddings"] = torch.cat(emb_chunks, dim=0)
            metrics["_labels"] = y_true[: metrics["_embeddings"].shape[0]]
        if train:
            diag = GradientDiagnostics.inspect(self.model)
            metrics["last_grad_norm"] = round(last_grad_norm, 6)
            metrics["grad_status"] = diag["status"]
        return metrics

    def _save_named_checkpoint(self, filename: str, epoch: int, metrics: Dict[str, float]) -> Path:
        ckpt_path = self.checkpoint_manager.checkpoint_dir / filename
        payload = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "metrics": metrics,
            "config": self.checkpoint_meta_config,
        }
        torch.save(payload, ckpt_path)
        save_json(
            {"filepath": ckpt_path.name, "sha256": compute_sha256(ckpt_path), "epoch": epoch, "metrics": metrics},
            ckpt_path.with_suffix(".json"),
        )
        return ckpt_path

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        resume: bool = False,
    ) -> Dict[str, Any]:
        """Run full supervised unimodal training and persist best, final, EMA, and optimizer checkpoints."""
        save_json(self.checkpoint_meta_config, self.checkpoint_manager.checkpoint_dir / "config_snapshot.json")
        start_epoch = self.maybe_resume(resume=resume)
        history: List[Dict[str, Any]] = []
        best_score: Optional[Tuple[float, float]] = None
        best_epoch = 0
        best_acc = -1.0
        best_roc = -1.0
        best_f1 = -1.0

        for epoch in range(start_epoch, self.epochs + 1):
            t0 = time.perf_counter()
            tr = self._run_epoch(train_loader, train=True, capture_embeddings=False)
            va = self._run_epoch(val_loader, train=False, capture_embeddings=True)

            if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(va["loss"])
            else:
                self.scheduler.step()

            mon_key = self.early_stopping.metric_name
            mon_val = float(va["loss"] if mon_key == "val_loss" else va[mon_key])
            improved_es = self.early_stopping.step(mon_val)

            # Tie-break equal validation ROC-AUC using lower validation loss so epoch 1 never freezes trivially
            candidate_score = (
                (-float(va["loss"]), float(va["roc_auc"]))
                if mon_key == "val_loss"
                else (float(va["roc_auc"]), -float(va["loss"]))
            )
            is_best = best_score is None or candidate_score > best_score or improved_es
            if is_best:
                best_score = candidate_score
                best_epoch = epoch

            va_float_metrics = {
                "loss": float(va["loss"]),
                "accuracy": float(va["accuracy"]),
                "balanced_accuracy": float(va["balanced_accuracy"]),
                "precision": float(va["precision"]),
                "recall": float(va["recall"]),
                "sensitivity": float(va["sensitivity"]),
                "specificity": float(va["specificity"]),
                "f1_score": float(va["f1_score"]),
                "roc_auc": float(va["roc_auc"]),
                "pr_auc": float(va["pr_auc"]),
                "mcc": float(va["mcc"]),
                "brier_score": float(va["brier_score"]),
            }
            saved_ckpt = self.checkpoint_manager.save_checkpoint(
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                scaler=self.amp_mgr.scaler,
                epoch=epoch,
                global_step=epoch * max(1, len(train_loader)),
                metrics=va_float_metrics,
                is_best=is_best,
                config=self.checkpoint_meta_config,
            )

            if va_float_metrics["accuracy"] > best_acc:
                best_acc = va_float_metrics["accuracy"]
                self._save_named_checkpoint("best_accuracy.pt", epoch, va_float_metrics)
            if va_float_metrics["roc_auc"] > best_roc:
                best_roc = va_float_metrics["roc_auc"]
                self._save_named_checkpoint("best_roc_auc.pt", epoch, va_float_metrics)
            if va_float_metrics["f1_score"] > best_f1:
                best_f1 = va_float_metrics["f1_score"]
                self._save_named_checkpoint("best_f1.pt", epoch, va_float_metrics)

            lr_now = float(self.optimizer.param_groups[0]["lr"])
            hw = self.tracker.get_hardware_telemetry()
            ckpt_size_bytes = int(saved_ckpt.stat().st_size) if saved_ckpt.exists() else 0

            self.tb_logger.log_scalars(
                epoch,
                {
                    "Loss/train": float(tr["loss"]),
                    "Loss/val": float(va["loss"]),
                    "ROC_AUC/train": float(tr["roc_auc"]),
                    "ROC_AUC/val": float(va["roc_auc"]),
                    "PR_AUC/val": float(va["pr_auc"]),
                    "Accuracy/val": float(va["accuracy"]),
                    "F1/val": float(va["f1_score"]),
                    "LR": lr_now,
                    "GradNorm/train": float(tr.get("last_grad_norm", 0.0)),
                    "System/cpu_percent": float(hw["cpu_percent"]),
                    "System/ram_used_gb": float(hw["ram_used_gb"]),
                },
            )
            self.tb_logger.log_model_weights_and_grads(epoch, self.model)
            if "_embeddings" in va:
                self.tb_logger.log_embeddings(f"{self.modality}_val", va["_embeddings"], va["_labels"], epoch)

            row = {
                "modality": self.modality,
                "epoch": epoch,
                "lr": lr_now,
                "train_loss": float(tr["loss"]),
                "train_accuracy": float(tr["accuracy"]),
                "train_roc_auc": float(tr["roc_auc"]),
                "val_loss": float(va["loss"]),
                "val_accuracy": float(va["accuracy"]),
                "val_balanced_accuracy": float(va["balanced_accuracy"]),
                "val_precision": float(va["precision"]),
                "val_recall": float(va["recall"]),
                "val_specificity": float(va["specificity"]),
                "val_f1_score": float(va["f1_score"]),
                "val_roc_auc": float(va["roc_auc"]),
                "val_pr_auc": float(va["pr_auc"]),
                "val_mcc": float(va["mcc"]),
                "last_grad_norm": float(tr.get("last_grad_norm", 0.0)),
                "is_best": bool(is_best),
                "epoch_time_s": round(time.perf_counter() - t0, 3),
                "data_load_s": round(float(tr["data_load_sec"]) + float(va["data_load_sec"]), 3),
                "cpu_percent": float(hw["cpu_percent"]),
                "ram_used_gb": float(hw["ram_used_gb"]),
                "checkpoint_size_bytes": ckpt_size_bytes,
            }
            history.append(row)
            self.tracker.log_event("epoch_end", row)
            logger.info(
                "[%s] Epoch %d/%d | tr_loss=%.4f tr_auc=%.4f | va_loss=%.4f va_auc=%.4f va_f1=%.4f%s",
                self.modality.upper(),
                epoch,
                self.epochs,
                tr["loss"],
                tr["roc_auc"],
                va["loss"],
                va["roc_auc"],
                va["f1_score"],
                " *BEST*" if is_best else "",
            )

            if self.early_stopping.should_stop:
                logger.info("[%s] Early stopping triggered at epoch %d.", self.modality.upper(), epoch)
                break

        # Persist explicit final_model.pt, model_ema.pt, and optimizer/scheduler states alongside SHA-256 JSONs
        final_path = self.checkpoint_manager.checkpoint_dir / "final_model.pt"
        final_payload = {
            "epoch": history[-1]["epoch"] if history else 0,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "config": self.checkpoint_meta_config,
        }
        torch.save(final_payload, final_path)
        torch.save(self.optimizer.state_dict(), self.checkpoint_manager.checkpoint_dir / "optimizer_state.pt")
        torch.save(self.scheduler.state_dict(), self.checkpoint_manager.checkpoint_dir / "scheduler_state.pt")
        save_json(
            {"filepath": final_path.name, "sha256": compute_sha256(final_path), "best_epoch": best_epoch},
            final_path.with_suffix(".json"),
        )

        ema_path: Optional[Path] = None
        if self.ema is not None:
            ema_path = self.checkpoint_manager.checkpoint_dir / "model_ema.pt"
            ema_state = dict(self.model.state_dict())
            for k, v in self.ema.shadow.items():
                if k in ema_state:
                    ema_state[k] = v.detach().cpu().clone()
            torch.save(
                {"epoch": history[-1]["epoch"] if history else 0, "model_state_dict": ema_state, "config": self.checkpoint_meta_config},
                ema_path,
            )
            save_json(
                {"filepath": ema_path.name, "sha256": compute_sha256(ema_path), "best_epoch": best_epoch},
                ema_path.with_suffix(".json"),
            )

        hist_df = pd.DataFrame(history)
        hist_path = self.checkpoint_manager.checkpoint_dir / "training_history.csv"
        if resume and hist_path.exists() and start_epoch > 1:
            prev_df = pd.read_csv(hist_path)
            hist_df = pd.concat([prev_df[prev_df["epoch"] < start_epoch], hist_df], ignore_index=True)
        hist_df.to_csv(hist_path, index=False)
        self.tb_logger.close()
        self.tracker.finalize({"best_epoch": best_epoch, "epochs_completed": len(hist_df), "best_roc_auc": best_roc})
        return {
            "history": history,
            "best_epoch": best_epoch,
            "best_checkpoint": self.checkpoint_manager.checkpoint_dir / "best_model.pt",
            "final_checkpoint": final_path,
            "ema_checkpoint": ema_path,
            "tensorboard_dir": str(self.tb_logger.log_dir),
            "experiment_summary": str(self.tracker.exp_dir / "experiment_summary.json"),
        }


def load_unimodal_checkpoint(
    checkpoint_path: Union[str, Path],
    config: Dict[str, Any],
    device: torch.device = torch.device("cpu"),
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Externally load a Phase 3 unimodal expert checkpoint with SHA-256 integrity verification."""
    resolved = resolve_project_path(checkpoint_path)
    if not resolved.exists():
        raise CheckpointError(f"Unimodal checkpoint not found: {resolved}")

    meta_json = resolved.with_suffix(".json")
    if meta_json.exists():
        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        expected = meta.get("sha256", "")
        actual = compute_sha256(resolved)
        if expected and actual != expected:
            raise CheckpointError(f"SHA-256 mismatch on {resolved}: expected {expected}, got {actual}")

    payload = torch.load(resolved, map_location=device, weights_only=False)
    ckpt_cfg = payload.get("config", {})
    modality = ckpt_cfg.get("modality")
    if not modality:
        raise CheckpointError(f"Checkpoint {resolved} missing 'config.modality' metadata.")

    model = build_unimodal_expert(
        modality=modality,
        config=config,
        in_features=ckpt_cfg.get("in_features"),
    )
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, payload


def evaluate_unimodal_expert(
    modality: str,
    checkpoint_path: Union[str, Path],
    test_loader: DataLoader,
    config: Dict[str, Any],
    device: torch.device,
    output_dir: Union[str, Path],
    loss_fn: Optional[nn.Module] = None,
) -> Dict[str, Any]:
    """Evaluate a trained expert on held-out test split, preserving raw probabilities & error cases."""
    model, ckpt_payload = load_unimodal_checkpoint(checkpoint_path, config=config, device=device)
    criterion = loss_fn if loss_fn is not None else nn.CrossEntropyLoss().to(device)

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, Any]] = []
    losses: List[float] = []
    with torch.no_grad():
        for batch in test_loader:
            x, y = _extract_batch_inputs(batch, device)
            logits, _ = _forward_logits_and_embed(model, x)
            loss = criterion(logits, y)
            losses.append(float(loss.item()))

            logits_cpu = logits.detach().float().cpu().numpy()
            probs_cpu = F.softmax(logits.detach().float(), dim=-1).cpu().numpy()
            y_cpu = y.cpu().numpy()
            pids = [str(p) for p in batch["patient_id"]]
            sids = [str(s) for s in batch["sample_id"]]
            subtypes = [str(s) for s in batch.get("subtype_label", [""] * len(pids))]

            for i in range(len(pids)):
                prob_pos = float(probs_cpu[i, 1])
                y_true_i = int(y_cpu[i])
                y_pred_i = int(prob_pos >= 0.5)
                rows.append(
                    {
                        "sample_id": sids[i],
                        "patient_id": pids[i],
                        "modality": modality,
                        "subtype_label": subtypes[i],
                        "y_true": y_true_i,
                        "y_pred": y_pred_i,
                        "prob_pos": prob_pos,
                        "prob_neg": float(probs_cpu[i, 0]),
                        "logit_0": float(logits_cpu[i, 0]),
                        "logit_1": float(logits_cpu[i, 1]),
                        "abs_error": abs(prob_pos - float(y_true_i)),
                        "is_correct": bool(y_pred_i == y_true_i),
                    }
                )

    pred_df = pd.DataFrame(rows)
    pred_df.to_parquet(out_root / "test_predictions.parquet", index=False)

    sample_metrics = compute_classification_metrics(
        pred_df["y_true"].to_numpy(),
        pred_df["prob_pos"].to_numpy(),
    )
    sample_metrics["test_loss"] = float(np.mean(losses)) if losses else 0.0
    sample_metrics["sample_count"] = int(len(pred_df))
    sample_metrics["patient_count"] = int(pred_df["patient_id"].nunique())

    # Patient-level aggregated metrics (mean predicted probability per unique patient)
    pat_df = pred_df.groupby("patient_id", as_index=False).agg(
        y_true=("y_true", "max"),
        prob_pos=("prob_pos", "mean"),
        sample_count=("sample_id", "count"),
    )
    patient_metrics = compute_classification_metrics(
        pat_df["y_true"].to_numpy(),
        pat_df["prob_pos"].to_numpy(),
    )

    # Error Analysis (false positives, false negatives, imbalance observations)
    misclassified = pred_df[~pred_df["is_correct"]].sort_values("abs_error", ascending=False).reset_index(drop=True)
    misclassified.to_csv(out_root / "misclassified_samples.csv", index=False)
    fp_cnt = int(((pred_df["y_true"] == 0) & (pred_df["y_pred"] == 1)).sum())
    fn_cnt = int(((pred_df["y_true"] == 1) & (pred_df["y_pred"] == 0)).sum())
    pos_cnt = int((pred_df["y_true"] == 1).sum())
    neg_cnt = int((pred_df["y_true"] == 0).sum())

    return {
        "modality": modality,
        "checkpoint_epoch": int(ckpt_payload.get("epoch", 0)),
        "sample_metrics": sample_metrics,
        "patient_metrics": patient_metrics,
        "error_analysis": {
            "total_test_samples": len(pred_df),
            "misclassified_count": int(len(misclassified)),
            "error_rate_pct": round(100.0 * len(misclassified) / max(1, len(pred_df)), 2),
            "false_positives": fp_cnt,
            "false_negatives": fn_cnt,
            "test_positive_count": pos_cnt,
            "test_negative_count": neg_cnt,
            "imbalance_ratio_pos_to_neg": round(pos_cnt / max(1, neg_cnt), 3),
            "top_failure_cases": misclassified[
                ["sample_id", "patient_id", "subtype_label", "y_true", "y_pred", "prob_pos", "abs_error"]
            ]
            .head(5)
            .to_dict(orient="records"),
        },
        "predictions_path": str(out_root / "test_predictions.parquet"),
        "misclassified_path": str(out_root / "misclassified_samples.csv"),
    }


def apply_seeded_weight_init(model: nn.Module, scheme: str = "composite", seed: int = 42) -> None:
    """Thin wrapper applying deterministic WeightInitializer."""
    WeightInitializer.apply_initialization(model, scheme=scheme, seed=seed)
