"""Phase 4: Missing-Modality Ablations (Exp 5-6) & BUSI Ultrasound Noise Robustness (Exp 7)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_phase3_fusion import Baseline7ModWrapper, _build_fold_tensors
from src.calibration import compute_calibration_metrics
from src.evaluation import apply_ultrasound_noise, compute_classification_metrics
from src.models import UltrasoundClassifier, Unified7ModalityFusionNet
from src.preprocessing.image import preprocess_modality_image
from src.utils.config import load_config
from src.utils.export import save_figure, save_table
from src.utils.logging import setup_logging_from_config
from src.utils.paths import ensure_dir, resolve_project_path
from src.utils.reproducibility import set_deterministic_seed


def _load_tcga_fold_checkpoint(ckpt_path: Path) -> torch.nn.Module:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = str(payload["arch"])
    ehr_dim = int(payload["ehr_in_features"])
    rna_dim = int(payload["rna_in_features"])
    if arch == "proposed_7mod":
        net: torch.nn.Module = Unified7ModalityFusionNet(
            d_embed=128,
            attn_dim=64,
            dropout=0.25,
            modality_dropout_prob=0.25,
            ehr_in_features=ehr_dim,
            rna_in_features=rna_dim,
        )
    else:
        net = Baseline7ModWrapper(
            arch=arch,
            ehr_in_features=ehr_dim,
            rna_in_features=rna_dim,
            d_embed=128,
            dropout=0.25,
        )
    net.load_state_dict(payload["model_state_dict"], strict=True)
    net.eval()
    return net


def run_exp5_6_ablations(exp_root: Path, eval_dir: Path) -> pd.DataFrame:
    """Run Exp 5 (single-drop) and Exp 6 (multi-missing / unimodal fallbacks) on held-out TCGA folds."""
    mm_dir = exp_root / "multimodal"
    cache_dir = exp_root / "phase2_embeddings"

    # Canonical 7-modality slot mapping: histopathology=2, mri=3, ehr=5, genomic(rna_cnv)=6
    scenarios: List[Tuple[str, str, Optional[Tuple[int, ...]]]] = [
        ("Exp 5 (Single-Drop)", "all_observed", None),
        ("Exp 5 (Single-Drop)", "drop_histopathology", (3, 5, 6)),
        ("Exp 5 (Single-Drop)", "drop_mri", (2, 5, 6)),
        ("Exp 5 (Single-Drop)", "drop_ehr", (2, 3, 6)),
        ("Exp 5 (Single-Drop)", "drop_rna_cnv", (2, 3, 5)),
        ("Exp 6 (Fallback)", "mri_only", (3,)),
        ("Exp 6 (Fallback)", "rna_only", (6,)),
        ("Exp 6 (Fallback)", "svs_only", (2,)),
        ("Exp 6 (Fallback)", "mri_plus_rna", (3, 6)),
        ("Exp 6 (Fallback)", "svs_plus_mri", (2, 3)),
        ("Exp 6 (Fallback)", "svs_mri_rna", (2, 3, 6)),
    ]

    model_dirs = [
        ("concat", "Exp 2: ConcatFusionNet", mm_dir / "concat_baseline"),
        ("late_fusion", "Exp 3: LateFusionEnsemble", mm_dir / "late_fusion"),
        ("proposed_7mod", "Exp 4: Proposed Unified 7-Mod", mm_dir / "proposed_folds"),
    ]

    # Preload fold data matched to checkpoint representation
    sample_pay = torch.load(mm_dir / "proposed_folds" / "fold_0_model.pt", map_location="cpu", weights_only=False)
    use_pca16 = str(sample_pay.get("rna_representation", "pca_16")) == "pca_16"
    fold_data = [_build_fold_tensors(cache_dir / f"tcga_fold_{f}_embeddings.pt", use_pca16=use_pca16) for f in range(5)]
    y_all = fold_data[0]["y"].numpy()
    n_tot = len(y_all)

    rows: List[Dict[str, Any]] = []
    for model_id, model_label, ckpt_sub_dir in model_dirs:
        fold_models = [_load_tcga_fold_checkpoint(ckpt_sub_dir / f"fold_{f}_model.pt") for f in range(5)]
        base_auc: Optional[float] = None
        base_f1: Optional[float] = None

        for exp_group, sc_name, keep_slots in scenarios:
            oof_probs = np.full(n_tot, np.nan, dtype=np.float64)
            weight_sum_err = 0.0

            for f in range(5):
                fd = fold_data[f]
                te_idx = fd["test_idx"]
                te_t = torch.from_numpy(te_idx)
                base_mask = fd["mask_7"][te_t].clone()
                if keep_slots is not None:
                    use_mask = torch.zeros_like(base_mask)
                    for s_i in keep_slots:
                        use_mask[:, s_i] = base_mask[:, s_i]
                else:
                    use_mask = base_mask

                elig = use_mask.any(dim=1).numpy()
                if not np.any(elig):
                    continue

                with torch.no_grad():
                    out = fold_models[f](
                        fd["tokens_7"][te_t][elig],
                        use_mask[elig],
                        task_type="t_stage",
                        raw_ehr=fd["raw_ehr"][te_t][elig],
                        raw_rna=fd["raw_rna"][te_t][elig],
                    )
                    probs = F.softmax(out["logits"], dim=-1)[:, 1].numpy()
                    oof_probs[te_idx[elig]] = probs

                    if "confidence_weights" in out:
                        w = out["confidence_weights"].numpy()
                        w_sum_diff = np.max(np.abs(w.sum(axis=1) - 1.0))
                        weight_sum_err = max(weight_sum_err, float(w_sum_diff))
                        absent = ~use_mask[elig].numpy()
                        if absent.any():
                            assert np.max(np.abs(w[absent])) == 0.0, f"Weight nonzero on missing slot in {sc_name}"

            valid = ~np.isnan(oof_probs)
            assert weight_sum_err <= 1e-4, f"Weight sum drift {weight_sum_err} in {model_id}/{sc_name}"
            m = compute_classification_metrics(y_all[valid], oof_probs[valid])
            cal = compute_calibration_metrics(y_all[valid], oof_probs[valid])

            if sc_name == "all_observed":
                base_auc = max(1e-6, float(m["roc_auc"]))
                base_f1 = max(1e-6, float(m["f1_score"]))

            rows.append(
                {
                    "experiment_group": exp_group,
                    "model_id": model_id,
                    "model_label": model_label,
                    "scenario": sc_name,
                    "n_eligible": int(np.sum(valid)),
                    "roc_auc": round(float(m["roc_auc"]), 4),
                    "pr_auc": round(float(m["pr_auc"]), 4),
                    "accuracy": round(float(m["accuracy"]), 4),
                    "f1_score": round(float(m["f1_score"]), 4),
                    "brier_score": round(float(cal["brier_score"]), 4),
                    "ece": round(float(cal["ece"]), 4),
                    "auc_retention_pct": round(100.0 * float(m["roc_auc"]) / float(base_auc), 2),
                    "f1_retention_pct": round(100.0 * float(m["f1_score"]) / float(base_f1), 2),
                }
            )

    df_out = pd.DataFrame(rows)
    save_table(df_out, eval_dir, "missing_modality_ablations", formats=("csv",))

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))
    for ax, grp_name, title in (
        (axes[0], "Exp 5 (Single-Drop)", "Exp 5: Single-Modality Drop (TCGA-122 OOF)"),
        (axes[1], "Exp 6 (Fallback)", "Exp 6: Multi-Missing & Unimodal Fallbacks"),
    ):
        sub_g = df_out[df_out["experiment_group"] == grp_name]
        for mid, lbl in (("concat", "Exp 2: Concat"), ("late_fusion", "Exp 3: LateFusion"), ("proposed_7mod", "Exp 4: Proposed 7-Mod")):
            s = sub_g[sub_g["model_id"] == mid]
            ax.plot(s["scenario"], s["auc_retention_pct"], marker="o", linewidth=1.8, label=lbl)
        ax.axhline(100.0, linestyle="--", color="gray", linewidth=1.0)
        ax.set_title(title)
        ax.set_ylabel("AUC Retention (%)")
        ax.tick_params(axis="x", rotation=28)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5)
    fig.tight_layout()
    save_figure(fig, eval_dir, "missing_modality_retention", dpi=300, formats=("png",))
    return df_out


def run_exp7_busi_noise(config: Dict[str, Any], exp_root: Path, eval_dir: Path, seed: int = 42) -> pd.DataFrame:
    """Evaluate saved BUSI Ultrasound checkpoint across Gaussian, Salt & Pepper, and Speckle noise."""
    us_ckpt = exp_root / "unimodal" / "ultrasound" / "best_model.pt"
    payload = torch.load(us_ckpt, map_location="cpu", weights_only=False)
    model = UltrasoundClassifier(in_channels=1, d_embed=128)
    model.load_state_dict(payload.get("model_state_dict", payload), strict=True)
    model.eval()

    manifest_df = pd.read_parquet(resolve_project_path("outputs/tables/curated_master_manifest.parquet"))
    busi_test = manifest_df[
        (manifest_df["modality"].astype(str).str.lower() == "ultrasound")
        & (manifest_df["split"].astype(str).str.lower() == "test")
        & (~manifest_df["is_corrupted"].astype(bool))
    ].sort_values("sample_id").reset_index(drop=True)

    images = torch.stack(
        [preprocess_modality_image(resolve_project_path(fp), modality="ultrasound", config=config, augment=False) for fp in busi_test["file_path"]],
        dim=0,
    )
    y_true = busi_test["label"].to_numpy(dtype=np.int64)

    sweeps: List[Tuple[str, List[float]]] = [
        ("gaussian", [0.00, 0.05, 0.10, 0.20, 0.30]),
        ("salt_pepper", [0.00, 0.02, 0.05, 0.10]),
        ("speckle", [0.00, 0.10, 0.20, 0.35]),
    ]
    rows: List[Dict[str, Any]] = []
    for ntype, levels in sweeps:
        for lvl in levels:
            noisy = apply_ultrasound_noise(images, noise_type=ntype, level=lvl, seed=seed)
            with torch.no_grad():
                logits, _ = model(noisy)
                probs = F.softmax(logits, dim=-1)[:, 1].numpy()
            m = compute_classification_metrics(y_true, probs)
            cal = compute_calibration_metrics(y_true, probs)
            rows.append(
                {
                    "dataset": "BUSI_Test",
                    "n_samples": int(len(y_true)),
                    "noise_type": ntype,
                    "severity": float(lvl),
                    "roc_auc": round(float(m["roc_auc"]), 4),
                    "pr_auc": round(float(m["pr_auc"]), 4),
                    "accuracy": round(float(m["accuracy"]), 4),
                    "balanced_accuracy": round(float(m["balanced_accuracy"]), 4),
                    "f1_score": round(float(m["f1_score"]), 4),
                    "brier_score": round(float(cal["brier_score"]), 4),
                    "ece": round(float(cal["ece"]), 4),
                }
            )

    df_out = pd.DataFrame(rows)
    save_table(df_out, eval_dir, "busi_ultrasound_noise", formats=("csv",))

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    for ntype, lbl in (("gaussian", "Gaussian (sigma)"), ("salt_pepper", "Salt & Pepper (p)"), ("speckle", "Speckle (sigma)")):
        s = df_out[df_out["noise_type"] == ntype]
        axes[0].plot(s["severity"], s["roc_auc"], marker="o", linewidth=1.8, label=lbl)
        axes[1].plot(s["severity"], s["f1_score"], marker="s", linewidth=1.8, label=lbl)
    axes[0].set_title("Exp 7: BUSI ROC-AUC Degradation (n=116)")
    axes[0].set_xlabel("Noise Severity")
    axes[0].set_ylabel("ROC-AUC")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Exp 7: BUSI F1-Score Degradation (n=116)")
    axes[1].set_xlabel("Noise Severity")
    axes[1].set_ylabel("F1-Score")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    save_figure(fig, eval_dir, "busi_ultrasound_noise", dpi=300, formats=("png",))
    return df_out


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Execute Phase 4 missing-modality ablations & noise robustness.")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    setup_logging_from_config(config)
    seed = int(config.get("project", {}).get("random_seed", 42))
    set_deterministic_seed(seed=seed, deterministic_algorithms=True)

    exp_root = resolve_project_path("outputs/final_experiments")
    eval_dir = ensure_dir(exp_root / "evaluation")

    run_exp5_6_ablations(exp_root, eval_dir)
    run_exp7_busi_noise(config, exp_root, eval_dir, seed=seed)

    print("PHASE 4 ABLATIONS & NOISE ROBUSTNESS (EXP 5-7) COMPLETED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
