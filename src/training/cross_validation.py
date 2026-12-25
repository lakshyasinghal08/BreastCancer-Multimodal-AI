"""Leakage-free k-fold Cross-Validation for Clinical, EHR, and Genomic tabular experts."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch

from src.datasets.modality_loaders import create_modality_dataloader
from src.evaluation.metrics import compute_classification_metrics
from src.models import build_unimodal_expert
from src.training.unimodal_trainer import (
    UnimodalTrainer,
    apply_seeded_weight_init,
    compute_inverse_frequency_weights,
    load_unimodal_checkpoint,
)
from src.utils.export import save_json, save_table
from src.utils.reproducibility import get_device, set_deterministic_seed


def run_tabular_kfold_cv(
    modality: str,
    manifest_df: pd.DataFrame,
    config: Dict[str, Any],
    base_dir: Optional[Union[str, Path]] = None,
    n_folds: int = 5,
    max_epochs: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Evaluate a tabular/genomic expert across patient-disjoint folds without preprocessing leakage."""
    seed = int(config.get("project", {}).get("random_seed", 42))
    device = get_device(str(config.get("project", {}).get("device", "auto")))
    mod_key = modality.lower()
    sub = manifest_df[manifest_df["modality"].astype(str).str.lower() == mod_key].copy()
    if mod_key == "genomic":
        sub = sub[~sub["is_cell_line"].astype(bool)].copy()
    sub = sub[sub["label"].astype(int) >= 0].reset_index(drop=True)

    folds = sorted([int(f) for f in sub["fold"].unique() if int(f) < n_folds])
    if len(folds) < 2:
        folds = list(range(min(n_folds, max(2, len(sub)))))
        sub["fold"] = np.arange(len(sub)) % len(folds)

    cfg_copy = {**config}
    if max_epochs is not None:
        uni_cfg = {**config.get("unimodal_training", {})}
        mods_cfg = {**uni_cfg.get("modalities", {})}
        mc = {**mods_cfg.get(mod_key, {}), "epochs": int(max_epochs)}
        mods_cfg[mod_key] = mc
        uni_cfg["modalities"] = mods_cfg
        cfg_copy["unimodal_training"] = uni_cfg

    uni_cfg_final = cfg_copy.get("unimodal_training", {})
    mod_cfg = uni_cfg_final.get("modalities", {}).get(mod_key, {})
    bs = int(mod_cfg.get("batch_size", 16))
    fold_rows: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp:
        for fold_idx in folds:
            set_deterministic_seed(seed + fold_idx, deterministic_algorithms=True)
            tr_df = sub[sub["fold"] != fold_idx].reset_index(drop=True)
            va_df = sub[sub["fold"] == fold_idx].reset_index(drop=True)
            if tr_df.empty or va_df.empty:
                continue

            tr_ds, tr_loader, enc = create_modality_dataloader(
                modality=mod_key,
                manifest_df=tr_df,
                split=None,
                config=cfg_copy,
                encoder=None,
                batch_size=bs,
                shuffle=True,
                base_dir=base_dir,
            )
            _, va_loader, _ = create_modality_dataloader(
                modality=mod_key,
                manifest_df=va_df,
                split=None,
                config=cfg_copy,
                encoder=enc,
                batch_size=bs,
                shuffle=False,
                base_dir=base_dir,
            )
            in_feat = int(getattr(tr_ds, "features").shape[1]) if hasattr(tr_ds, "features") else None
            model = build_unimodal_expert(mod_key, cfg_copy, in_features=in_feat)
            apply_seeded_weight_init(model, scheme="composite", seed=seed + fold_idx)
            cw = compute_inverse_frequency_weights(tr_loader, num_classes=2)

            trainer = UnimodalTrainer(
                modality=mod_key,
                model=model,
                config=cfg_copy,
                device=device,
                checkpoint_dir=Path(tmp) / f"{mod_key}_fold_{fold_idx}",
                in_features=in_feat,
                class_weights=cw,
                encoder_metadata=enc.to_metadata_dict() if enc is not None else {},
            )
            trainer.tb_logger.enabled = False
            trainer.ema = None
            fit_res = trainer.fit(tr_loader, va_loader, resume=False)
            best_m, _ = load_unimodal_checkpoint(fit_res["best_checkpoint"], config=cfg_copy, device=device)

            y_true: List[int] = []
            y_prob: List[float] = []
            with torch.no_grad():
                for b in va_loader:
                    logits = best_m(b["features"].to(device))
                    if isinstance(logits, tuple):
                        logits = logits[0]
                    probs = torch.softmax(logits.float(), dim=-1)[:, 1].cpu().numpy()
                    y_prob.extend(probs.tolist())
                    y_true.extend(b["label"].numpy().tolist())

            m_dict = compute_classification_metrics(np.asarray(y_true), np.asarray(y_prob))
            fold_rows.append(
                {
                    "modality": mod_key,
                    "fold": int(fold_idx),
                    "val_samples": int(len(y_true)),
                    "accuracy": float(m_dict["accuracy"]),
                    "balanced_accuracy": float(m_dict["balanced_accuracy"]),
                    "precision": float(m_dict["precision"]),
                    "recall": float(m_dict["recall"]),
                    "sensitivity": float(m_dict["sensitivity"]),
                    "specificity": float(m_dict["specificity"]),
                    "f1_score": float(m_dict["f1_score"]),
                    "roc_auc": float(m_dict["roc_auc"]),
                    "pr_auc": float(m_dict["pr_auc"]),
                    "mcc": float(m_dict["mcc"]),
                }
            )

    summary: Dict[str, Any] = {"modality": mod_key, "n_folds": len(fold_rows)}
    metric_keys = ("accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1_score", "roc_auc", "pr_auc", "mcc")
    k = max(1, len(fold_rows))
    for mk in metric_keys:
        vals = np.asarray([r[mk] for r in fold_rows], dtype=np.float64)
        mean_v = float(np.mean(vals)) if len(vals) else 0.0
        std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        ci_half = 1.96 * std_v / math.sqrt(k) if len(vals) > 1 else 0.0
        summary[f"{mk}_mean"] = round(mean_v, 4)
        summary[f"{mk}_std"] = round(std_v, 4)
        summary[f"{mk}_ci95_low"] = round(max(0.0, mean_v - ci_half), 4)
        summary[f"{mk}_ci95_high"] = round(min(1.0, mean_v + ci_half), 4)
    return fold_rows, summary


def export_cross_validation_reports(
    fold_records: List[Dict[str, Any]],
    summary_records: List[Dict[str, Any]],
    output_dir: Union[str, Path],
) -> Dict[str, Any]:
    """Persist k-fold cross-validation tables and JSON summary."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    folds_df = pd.DataFrame(fold_records)
    summary_df = pd.DataFrame(summary_records)
    save_table(folds_df, out_dir, "cross_validation_folds", formats=("csv", "md"))
    save_table(summary_df, out_dir, "cross_validation_summary", formats=("csv", "md", "tex"))
    payload = {"folds": fold_records, "summary": summary_records}
    save_json(payload, out_dir / "cross_validation_summary.json")
    return payload
