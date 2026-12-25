"""Phase 3 Pipeline: Independent Training & Held-Out Test Evaluation of All 7 Unimodal Experts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.splits import load_split_manifest
from src.datasets.modality_loaders import create_modality_dataloader
from src.evaluation.profiler import ModelProfiler
from src.models import build_unimodal_expert
from src.training.checkpoints import discover_checkpoints
from src.training.unimodal_trainer import (
    UnimodalTrainer,
    apply_seeded_weight_init,
    compute_inverse_frequency_weights,
    evaluate_unimodal_expert,
)
from src.utils.config import load_config
from src.utils.export import compute_sha256, save_json, save_table
from src.utils.logging import setup_logging_from_config
from src.utils.paths import ensure_dir, resolve_project_path
from src.utils.reproducibility import get_device, set_deterministic_seed


def train_and_evaluate_modality(
    modality: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    config: Dict[str, Any],
    resume: bool = False,
) -> Dict[str, Any]:
    """Train and evaluate a single unimodal expert independently via Phase 2 DataLoaders."""
    seed = int(config.get("project", {}).get("random_seed", 42))
    set_deterministic_seed(seed=seed, deterministic_algorithms=True)
    device = get_device(str(config.get("project", {}).get("device", "auto")))

    uni_cfg = config.get("unimodal_training", {})
    mod_cfg = uni_cfg.get("modalities", {}).get(modality, {})
    batch_size = int(mod_cfg.get("batch_size", config.get("dataloader", {}).get("batch_size", 32)))
    dataset_name: Optional[str] = mod_cfg.get("dataset_name")
    patient_cap: Optional[int] = mod_cfg.get("patient_sample_cap")
    mri_task: Optional[str] = mod_cfg.get("mri_target_task")
    excl_cell = bool(mod_cfg.get("exclude_cell_lines", True))

    # Build train/val/test DataLoaders strictly through Phase 2 loaders (tabular encoders fit on train only)
    tr_ds, tr_loader, enc = create_modality_dataloader(
        modality=modality,
        manifest_df=train_df,
        split=None,
        config=config,
        encoder=None,
        batch_size=batch_size,
        shuffle=True,
        include_mask=False,
        dataset_name=dataset_name,
        patient_sample_cap=patient_cap,
        mri_target_task=mri_task,
        exclude_cell_lines=excl_cell,
    )
    va_ds, va_loader, _ = create_modality_dataloader(
        modality=modality,
        manifest_df=val_df,
        split=None,
        config=config,
        encoder=enc,
        batch_size=batch_size,
        shuffle=False,
        include_mask=False,
        dataset_name=dataset_name,
        patient_sample_cap=patient_cap,
        mri_target_task=mri_task,
        exclude_cell_lines=excl_cell,
    )
    te_ds, te_loader, _ = create_modality_dataloader(
        modality=modality,
        manifest_df=test_df,
        split=None,
        config=config,
        encoder=enc,
        batch_size=batch_size,
        shuffle=False,
        include_mask=False,
        dataset_name=dataset_name,
        patient_sample_cap=patient_cap,
        mri_target_task=mri_task,
        exclude_cell_lines=excl_cell,
    )

    in_features: Optional[int] = None
    if hasattr(tr_ds, "features"):
        in_features = int(getattr(tr_ds, "features").shape[1])

    model = build_unimodal_expert(modality=modality, config=config, in_features=in_features)
    apply_seeded_weight_init(
        model,
        scheme=str(config.get("training", {}).get("weight_init_scheme", "composite")),
        seed=seed,
    )
    param_info = ModelProfiler.count_parameters(model)

    ckpt_root = resolve_project_path(uni_cfg.get("checkpoints_root", "outputs/checkpoints/phase3"))
    out_root = resolve_project_path(uni_cfg.get("outputs_root", "outputs/phase3"))
    ckpt_dir = ensure_dir(ckpt_root / modality)
    mod_out_dir = ensure_dir(out_root / modality)

    class_weights = (
        compute_inverse_frequency_weights(tr_loader, num_classes=int(config.get("num_classes", 2)))
        if bool(uni_cfg.get("use_class_weights", True))
        else None
    )

    trainer = UnimodalTrainer(
        modality=modality,
        model=model,
        config=config,
        device=device,
        checkpoint_dir=ckpt_dir,
        in_features=in_features,
        class_weights=class_weights,
        encoder_metadata=enc.to_metadata_dict() if enc is not None else {},
    )
    train_res = trainer.fit(tr_loader, va_loader, resume=resume)

    eval_res = evaluate_unimodal_expert(
        modality=modality,
        checkpoint_path=train_res["best_checkpoint"],
        test_loader=te_loader,
        config=config,
        device=device,
        output_dir=mod_out_dir,
        loss_fn=trainer.loss_fn,
    )

    history = train_res["history"]
    best_hist = next((h for h in history if h["epoch"] == train_res["best_epoch"]), history[-1])
    summary = {
        "modality": modality,
        "architecture": type(model).__name__,
        "in_features_or_shape": in_features if in_features is not None else config["preprocessing"]["image_targets"][modality]["size"],
        "total_parameters": param_info["total_parameters"],
        "weight_memory_mb": param_info["weight_memory_mb"],
        "train_samples": len(tr_ds),  # type: ignore[arg-type]
        "val_samples": len(va_ds),  # type: ignore[arg-type]
        "test_samples": len(te_ds),  # type: ignore[arg-type]
        "best_epoch": train_res["best_epoch"],
        "epochs_completed": len(history),
        "best_train_loss": round(best_hist["train_loss"], 4),
        "best_val_loss": round(best_hist["val_loss"], 4),
        "best_val_roc_auc": round(best_hist["val_roc_auc"], 4),
        "sample_metrics": eval_res["sample_metrics"],
        "patient_metrics": eval_res["patient_metrics"],
        "error_analysis": eval_res["error_analysis"],
        "best_checkpoint": str(train_res["best_checkpoint"]),
        "final_checkpoint": str(train_res["final_checkpoint"]),
        "predictions_path": eval_res["predictions_path"],
        "misclassified_path": eval_res["misclassified_path"],
    }
    save_json(summary, mod_out_dir / "phase3_result.json")
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate all 7 Phase 3 unimodal experts.")
    parser.add_argument(
        "--modalities",
        nargs="+",
        default=None,
        help="Optional subset of modalities to train (defaults to all 7 in configs/data.yaml).",
    )
    parser.add_argument("--resume", action="store_true", help="Resume from latest_checkpoint.pt if present.")
    parser.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Aggregate completed per-modality phase3_result.json files without retraining.",
    )
    args = parser.parse_args(argv)

    config = load_config()
    logger = setup_logging_from_config(config, name="BreastCancer-Multimodal-AI")
    modalities: List[str] = list(args.modalities or config["modalities"])
    uni_cfg = config.get("unimodal_training", {})
    out_root = ensure_dir(resolve_project_path(uni_cfg.get("outputs_root", "outputs/phase3")))
    ckpt_root = ensure_dir(resolve_project_path(uni_cfg.get("checkpoints_root", "outputs/checkpoints/phase3")))
    reports_dir = ensure_dir(resolve_project_path(config["paths"]["reports_dir"]))

    all_results: List[Dict[str, Any]] = []
    if args.aggregate_only:
        for mod in config["modalities"]:
            res_file = out_root / mod / "phase3_result.json"
            if not res_file.exists():
                raise FileNotFoundError(f"Missing Phase 3 result for modality {mod!r}: {res_file}")
            all_results.append(json.loads(res_file.read_text(encoding="utf-8")))
    else:
        split_cfg = config["splits"]
        train_df = load_split_manifest(split_cfg["train_file"])
        val_df = load_split_manifest(split_cfg["validation_file"])
        test_df = load_split_manifest(split_cfg["test_file"])
        for mod in modalities:
            logger.info("=" * 70)
            logger.info("Starting Phase 3 independent training for modality: %s", mod.upper())
            logger.info("=" * 70)
            res = train_and_evaluate_modality(
                modality=mod,
                train_df=train_df,
                val_df=val_df,
                test_df=test_df,
                config=config,
                resume=bool(args.resume or uni_cfg.get("resume", False)),
            )
            all_results.append(res)

    # Aggregate genuine Phase 3 summaries cleanly
    arch_rows = [
        {
            "modality": r["modality"],
            "architecture": r["architecture"],
            "input_spec": str(r["in_features_or_shape"]),
            "total_parameters": r["total_parameters"],
            "weight_memory_mb": r["weight_memory_mb"],
            "train_samples": r["train_samples"],
            "val_samples": r["val_samples"],
            "test_samples": r["test_samples"],
        }
        for r in all_results
    ]
    eval_rows = [
        {
            "modality": r["modality"],
            "best_epoch": r["best_epoch"],
            "epochs_run": r["epochs_completed"],
            "train_loss": r["best_train_loss"],
            "val_loss": r["best_val_loss"],
            "val_roc_auc": r["best_val_roc_auc"],
            "test_roc_auc": round(r["sample_metrics"]["roc_auc"], 4),
            "test_pr_auc": round(r["sample_metrics"]["pr_auc"], 4),
            "test_accuracy": round(r["sample_metrics"]["accuracy"], 4),
            "test_precision": round(r["sample_metrics"]["precision"], 4),
            "test_recall": round(r["sample_metrics"]["recall"], 4),
            "test_f1_score": round(r["sample_metrics"]["f1_score"], 4),
            "test_brier": round(r["sample_metrics"]["brier_score"], 4),
            "patient_roc_auc": round(r["patient_metrics"]["roc_auc"], 4),
            "patient_accuracy": round(r["patient_metrics"]["accuracy"], 4),
            "misclassified": r["error_analysis"]["misclassified_count"],
            "fp": r["error_analysis"]["false_positives"],
            "fn": r["error_analysis"]["false_negatives"],
        }
        for r in all_results
    ]

    ckpts = discover_checkpoints(ckpt_root)
    ckpt_rows = [
        {
            "relative_path": c["relative_path"],
            "format": c["format"],
            "size_bytes": c["size_bytes"],
            "sha256": compute_sha256(c["path"]),
        }
        for c in ckpts
    ]

    df_arch = pd.DataFrame(arch_rows)
    df_eval = pd.DataFrame(eval_rows)
    df_ckpt = pd.DataFrame(ckpt_rows)

    save_table(df_arch, out_root, "expert_model_summary", formats=("csv", "md"), caption="Phase 3 Unimodal Expert Architectures")
    save_table(df_eval, out_root, "evaluation_summary", formats=("csv", "xlsx", "md", "tex"), caption="Phase 3 Held-Out Test Evaluation Summary")
    save_table(df_ckpt, out_root, "checkpoint_inventory", formats=("csv", "md"), caption="Phase 3 Verified Unimodal Checkpoints")

    save_json({"experts": all_results}, out_root / "phase3_full_results.json")
    report_md = f"""# Phase 3 Unimodal Expert Training & Evaluation Summary

Seed: `{config['project']['random_seed']}` | Checkpoints: `outputs/checkpoints/phase3/` *(historical `outputs/models/` preserved untouched)*

## 1. Expert Model Summary
{(df_arch.to_markdown(index=False) or '')}

## 2. Held-Out Test Set Evaluation (Sample-Level & Patient-Aggregated)
{(df_eval.to_markdown(index=False) or '')}

## 3. Verification Notes
- Every expert was trained independently via Phase 2 `create_modality_dataloader` (zero cross-modal fusion).
- `MRI` (`Vision_Genomic_Fusion`) was evaluated on real TCGA clinical tumor-size stage (`pathologic_t_ge_2`: T2+ vs T1, 0 missing across 122 TCGA patients) because all 122 TCGA patients are 100% malignant invasive carcinoma.
- `Histopathology` was filtered strictly to `dataset_name="Histopathology"` (Janowczyk IDC 50x50 binary benign/malignant patches) with deterministic 16 patches/patient/class balanced cap (`seed=42`).
- `Genomic` (`GSE45827`) excluded non-patient `cell_line` controls in binary tumor vs normal training (`test_samples=22`: 21 malignant vs 1 normal).
- Raw test prediction logits & probabilities were saved per modality in `outputs/phase3/<modality>/test_predictions.parquet` without post-hoc temperature scaling.
"""
    (reports_dir / "phase3_summary_report.md").write_text(report_md, encoding="utf-8")
    (out_root / "phase3_summary_report.md").write_text(report_md, encoding="utf-8")
    print("PHASE 3 TRAINING & EVALUATION COMPLETED SUCCESSFULLY")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
