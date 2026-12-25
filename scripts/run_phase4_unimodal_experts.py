"""Phase 4 Orchestrator: Pre-Audit, Missing Expert Completion, 5-Fold CV, Parity Export & Dashboard."""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.splits import load_split_manifest  # noqa: E402 - triggers src OpenMP/mpmath guards
import pandas as pd
import psutil
import torch

from scripts.train_phase3_unimodal_experts import train_and_evaluate_modality
from src.datasets.modality_loaders import IMAGE_MODALITIES, create_modality_dataloader
from src.datasets.package import MODALITIES
from src.deployment.exporter import export_and_verify_expert
from src.explainability.hooks import ExplainabilityHookManager
from src.training.checkpoints import discover_checkpoints
from src.training.cross_validation import export_cross_validation_reports, run_tabular_kfold_cv
from src.training.pretraining_audit import run_pretraining_modality_audit
from src.training.tensorboard_logger import TensorBoardLogger
from src.training.unimodal_trainer import load_unimodal_checkpoint
from src.utils.config import load_config
from src.utils.export import save_json, save_table
from src.utils.logging import setup_logging_from_config
from src.utils.paths import ensure_dir, get_project_root, resolve_project_path
from src.utils.reproducibility import set_deterministic_seed
from src.visualization.phase4_training_plots import generate_phase4_expert_figures


def _profile_expert_inference(
    modality: str,
    model: torch.nn.Module,
    sample_batch: Any,
    device: torch.device,
) -> Dict[str, Any]:
    """Measure real CPU/GPU inference latency and attach explainability hook readiness check."""
    model.eval()
    x = sample_batch["image"] if modality in IMAGE_MODALITIES else sample_batch["features"]
    x = x.to(device)
    hooks = ExplainabilityHookManager(model)
    hook_ok = hooks.attach()
    hooks.prepare_input_attribution(x[:1])

    with torch.no_grad():
        t0 = time.perf_counter()
        _ = model(x)
        elapsed_ms = 1000.0 * (time.perf_counter() - t0)
    has_acts = "target" in hooks.activations
    hooks.detach()
    return {
        "modality": modality,
        "batch_size": int(x.shape[0]),
        "inference_ms_per_batch": round(elapsed_ms, 4),
        "explainability_hook_attached": bool(hook_ok),
        "activation_hook_captured": bool(has_acts),
    }


def _sync_tensorboard_from_history(
    modality: str,
    hist_path: Path,
    experiments_dir: Path,
) -> str:
    """Populate structured TensorBoard scalar logs for completed experts lacking a Phase 4 run folder."""
    tb_dir = experiments_dir / f"phase4_unimodal_{modality}" / "tensorboard"
    if (tb_dir / "scalars.jsonl").exists() or not hist_path.exists():
        return str(tb_dir)
    tb = TensorBoardLogger(tb_dir, enabled=True)
    df = pd.read_csv(hist_path)
    for _, row in df.iterrows():
        ep = int(row["epoch"])
        tb.log_scalars(
            ep,
            {
                "Loss/train": float(row.get("train_loss", 0.0)),
                "Loss/val": float(row.get("val_loss", 0.0)),
                "ROC_AUC/train": float(row.get("train_roc_auc", 0.0)),
                "ROC_AUC/val": float(row.get("val_roc_auc", 0.0)),
                "PR_AUC/val": float(row.get("val_pr_auc", 0.0)),
                "Accuracy/val": float(row.get("val_accuracy", 0.0)),
                "F1/val": float(row.get("val_f1_score", 0.0)),
                "LR": float(row.get("lr", 0.0)),
            },
        )
    tb.close()
    return str(tb_dir)


def main() -> int:
    config = load_config()
    seed = int(config.get("project", {}).get("random_seed", 42))
    set_deterministic_seed(seed=seed, deterministic_algorithms=True)
    logger = setup_logging_from_config(config, name="Phase4UnimodalPipeline")
    root = get_project_root()

    uni_cfg = config.get("unimodal_training", {})
    ckpt_root = ensure_dir(resolve_project_path(uni_cfg.get("checkpoints_root", "outputs/checkpoints/phase3")))
    out_root = ensure_dir(resolve_project_path(uni_cfg.get("outputs_root", "outputs/phase3")))
    p4_dir = ensure_dir(resolve_project_path(uni_cfg.get("phase4_outputs_root", "outputs/phase4_experts")))
    fig_dir = ensure_dir(root / "outputs" / "figures" / "phase4_experts")
    exp_dir = ensure_dir(resolve_project_path(config.get("paths", {}).get("experiments_dir", "outputs/experiments")))

    # Task 1: Load repaired manifest & run pre-training audit across all 7 modalities
    manifest_path = root / "outputs" / "tables" / "curated_master_manifest.parquet"
    manifest_df = pd.read_parquet(manifest_path)
    valid_df = manifest_df[~manifest_df["is_corrupted"].astype(bool)].reset_index(drop=True)
    run_pretraining_modality_audit(manifest_df, base_dir=root, output_dir=p4_dir)

    splits_dir = resolve_project_path(config["paths"]["splits_dir"])
    train_df = load_split_manifest(splits_dir / "train.parquet")
    val_df = load_split_manifest(splits_dir / "validation.parquet")
    test_df = load_split_manifest(splits_dir / "test.parquet")

    # Task 2 & 5: Preserve completed genuine Phase 3 experts; train/complete any missing expert (histopathology)
    results_by_mod: Dict[str, Dict[str, Any]] = {}
    for mod in MODALITIES:
        res_path = out_root / mod / "phase3_result.json"
        best_ckpt = ckpt_root / mod / "best_model.pt"
        pred_path = out_root / mod / "test_predictions.parquet"
        if res_path.exists() and best_ckpt.exists() and pred_path.exists():
            logger.info("[%s] Found completed genuine checkpoint & test predictions; preserving.", mod.upper())
            results_by_mod[mod] = json.loads(res_path.read_text(encoding="utf-8"))
            _sync_tensorboard_from_history(mod, ckpt_root / mod / "training_history.csv", exp_dir)
        else:
            resume_flag = (ckpt_root / mod / "latest_checkpoint.pt").exists()
            logger.info("[%s] Training/completing expert (resume=%s)...", mod.upper(), resume_flag)
            results_by_mod[mod] = train_and_evaluate_modality(
                modality=mod,
                train_df=train_df,
                val_df=val_df,
                test_df=test_df,
                config=config,
                resume=resume_flag,
            )

    # Tasks 10, 11, 15, 16: Load every expert, verify parity export (TorchScript + ONNX attempt), profile & hooks
    export_reports: Dict[str, Dict[str, Any]] = {}
    prof_experts: Dict[str, Dict[str, Any]] = {}
    tol = float(uni_cfg.get("export_tolerance", 1e-4))
    do_ts = bool(uni_cfg.get("export_torchscript", True))
    do_onnx = bool(uni_cfg.get("export_onnx", True))
    device = torch.device("cpu")

    for mod in MODALITIES:
        best_ckpt = ckpt_root / mod / "best_model.pt"
        model, payload = load_unimodal_checkpoint(best_ckpt, config=config, device=device)
        in_feat = payload.get("config", {}).get("in_features")

        # Export TorchScript (+ ONNX attempt) with numerical parity check
        exp_rep = export_and_verify_expert(
            modality=mod,
            model=model,
            config=config,
            export_dir=ckpt_root / mod,
            in_features=in_feat,
            tolerance=tol,
            export_torchscript=do_ts,
            export_onnx=do_onnx,
        )
        export_reports[mod] = exp_rep

        # Fit tabular encoder on train_df only (zero leakage), then evaluate/profile on test_df
        mod_cfg = uni_cfg.get("modalities", {}).get(mod, {})
        tr_enc = None
        if mod not in IMAGE_MODALITIES:
            _, _, tr_enc = create_modality_dataloader(
                modality=mod,
                manifest_df=train_df,
                split=None,
                config=config,
                encoder=None,
                batch_size=8,
                shuffle=False,
                include_mask=False,
                exclude_cell_lines=bool(mod_cfg.get("exclude_cell_lines", True)),
                base_dir=root,
            )
        _, te_loader, _ = create_modality_dataloader(
            modality=mod,
            manifest_df=test_df,
            split=None,
            config=config,
            encoder=tr_enc,
            batch_size=8,
            shuffle=False,
            include_mask=False,
            dataset_name=mod_cfg.get("dataset_name"),
            patient_sample_cap=1 if mod in IMAGE_MODALITIES else None,
            mri_target_task=mod_cfg.get("mri_target_task"),
            exclude_cell_lines=bool(mod_cfg.get("exclude_cell_lines", True)),
            base_dir=root,
        )
        sample_batch = next(iter(te_loader))
        prof_experts[mod] = _profile_expert_inference(mod, model, sample_batch, device=device)

    mem = psutil.virtual_memory()
    profiling_report = {
        "generated_at": datetime.now().isoformat(),
        "cpu_percent": psutil.cpu_percent(interval=None),
        "ram_used_gb": round(mem.used / (1024**3), 2),
        "ram_total_gb": round(mem.total / (1024**3), 2),
        "experts": prof_experts,
    }
    save_json(profiling_report, p4_dir / "training_profiling_report.json")
    save_json(export_reports, p4_dir / "export_verification_summary.json")

    # Task 12: Genuine 5-Fold Cross-Validation for Clinical, EHR, and Genomic
    cv_folds_all: List[Dict[str, Any]] = []
    cv_summaries: List[Dict[str, Any]] = []
    n_folds = int(uni_cfg.get("cross_validation_folds", 5))
    for tab_mod in ("clinical", "ehr", "genomic"):
        logger.info("Running %d-fold leakage-free CV for %s...", n_folds, tab_mod)
        f_rows, s_row = run_tabular_kfold_cv(
            modality=tab_mod,
            manifest_df=valid_df,
            config=config,
            base_dir=root,
            n_folds=n_folds,
            max_epochs=5 if tab_mod == "genomic" else 10,
        )
        cv_folds_all.extend(f_rows)
        cv_summaries.append(s_row)
    export_cross_validation_reports(cv_folds_all, cv_summaries, output_dir=p4_dir)

    # Task 14: Consolidated comparison tables & checkpoint inventory across all 7 experts
    comp_rows: List[Dict[str, Any]] = []
    for mod in MODALITIES:
        r = results_by_mod[mod]
        sm = r["sample_metrics"]
        pm = r["patient_metrics"]
        ea = r["error_analysis"]
        ex = export_reports[mod]
        comp_rows.append(
            {
                "modality": mod,
                "architecture": r["architecture"],
                "total_parameters": int(r["total_parameters"]),
                "weight_memory_mb": float(r["weight_memory_mb"]),
                "best_epoch": int(r["best_epoch"]),
                "epochs_completed": int(r["epochs_completed"]),
                "train_samples": int(r["train_samples"]),
                "val_samples": int(r["val_samples"]),
                "test_samples": int(r["test_samples"]),
                "test_accuracy": round(float(sm["accuracy"]), 4),
                "test_balanced_accuracy": round(float(sm["balanced_accuracy"]), 4),
                "test_precision": round(float(sm["precision"]), 4),
                "test_recall_sensitivity": round(float(sm["recall"]), 4),
                "test_specificity": round(float(sm["specificity"]), 4),
                "test_f1_score": round(float(sm["f1_score"]), 4),
                "test_roc_auc": round(float(sm["roc_auc"]), 4),
                "test_pr_auc": round(float(sm["pr_auc"]), 4),
                "test_mcc": round(float(sm["mcc"]), 4),
                "patient_roc_auc": round(float(pm["roc_auc"]), 4),
                "misclassified": int(ea["misclassified_count"]),
                "torchscript_parity_ok": bool(ex["torchscript"].get("parity_passed", False)),
                "torchscript_max_diff": ex["torchscript"].get("max_logit_abs_diff"),
                "onnx_status": ex["onnx"].get("status"),
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    save_table(comp_df, p4_dir, "expert_comparison_table", formats=("csv", "md", "tex", "xlsx"))

    # Keep consolidated phase3/ outputs synchronized across all 7 experts too
    save_table(comp_df, out_root, "evaluation_summary", formats=("csv", "md", "tex", "xlsx"))
    ckpts = discover_checkpoints(ckpt_root)
    ckpt_df = pd.DataFrame(ckpts)
    save_table(ckpt_df, p4_dir, "checkpoint_export_registry", formats=("csv", "md"))
    save_table(ckpt_df, out_root, "checkpoint_inventory", formats=("csv", "md"))

    # Task 14 & 17: Real Diagnostic Plots & Phase 4 Training Dashboard
    figs = generate_phase4_expert_figures(
        results_by_mod=results_by_mod,
        checkpoints_root=ckpt_root,
        outputs_root=out_root,
        cv_summary=cv_summaries,
        export_reports=export_reports,
        profiling_report=profiling_report,
        output_dir=fig_dir,
    )
    save_json({"generated_at": datetime.now().isoformat(), "figures": figs}, p4_dir / "phase4_figures_manifest.json")
    save_json({"results": results_by_mod, "exports": export_reports, "cv": cv_summaries}, p4_dir / "phase4_master_summary.json")
    logger.info("Phase 4 unimodal expert orchestration complete across all 7 modalities.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
