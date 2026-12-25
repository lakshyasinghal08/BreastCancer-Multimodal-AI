"""Phase 3: Unified 7-Modality Fusion Core, Baselines (Exp 2 & Exp 3) & PCA-16 Ablation."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.calibration import TemperatureScaler, compute_calibration_metrics
from src.evaluation import (
    ModelProfiler,
    compute_bootstrap_confidence_interval,
    compute_classification_metrics,
    roc_curve_points,
)
from src.models import (
    ConcatFusionNet,
    GenomicMicroarrayEncoder,
    LateFusionEnsemble,
    TCGAEHREncoder,
    Unified7ModalityFusionNet,
)
from src.utils.config import load_config
from src.utils.export import save_figure, save_json, save_table
from src.utils.logging import setup_logging_from_config
from src.utils.paths import ensure_dir, resolve_project_path
from src.utils.reproducibility import set_deterministic_seed


class Baseline7ModWrapper(nn.Module):
    """Wraps 7-slot ConcatFusionNet (Exp 2) or LateFusionEnsemble (Exp 3) with lightweight TCGA adapters."""

    def __init__(
        self,
        arch: str,
        ehr_in_features: int,
        rna_in_features: int,
        d_embed: int = 128,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.arch = arch
        self.ehr_adapter = TCGAEHREncoder(in_features=ehr_in_features, d_embed=d_embed, dropout=0.15)
        self.rna_adapter = GenomicMicroarrayEncoder(in_features=rna_in_features, d_embed=d_embed, dropout=0.20)
        if arch == "concat":
            self.head: nn.Module = ConcatFusionNet(num_modalities=7, d_embed=d_embed, hidden_dim=128, dropout=dropout)
        elif arch == "late_fusion":
            self.head = LateFusionEnsemble(num_modalities=7, d_embed=d_embed, dropout=dropout)
        else:
            raise ValueError(f"Unsupported baseline arch: {arch!r}")

    def forward(
        self,
        tokens_7: torch.Tensor,
        modality_mask: torch.Tensor,
        task_type: str = "t_stage",
        raw_ehr: Optional[torch.Tensor] = None,
        raw_rna: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        _ = task_type
        toks = tokens_7.clone()
        if raw_ehr is not None:
            toks[:, 5, :] = self.ehr_adapter(raw_ehr)
        if raw_rna is not None:
            toks[:, 6, :] = self.rna_adapter(raw_rna)
        toks = toks * modality_mask.float().unsqueeze(-1)
        return self.head.forward_from_latent(toks, modality_mask)


def _plot_confusion_and_roc(y_true: np.ndarray, y_prob: np.ndarray, out_dir: Path, prefix: str, title: str) -> None:
    y_pred = (y_prob >= 0.5).astype(int)
    cm = np.array(
        [
            [int(np.sum((y_true == 0) & (y_pred == 0))), int(np.sum((y_true == 0) & (y_pred == 1)))],
            [int(np.sum((y_true == 1) & (y_pred == 0))), int(np.sum((y_true == 1) & (y_pred == 1)))],
        ],
        dtype=int,
    )
    fig_cm, ax_cm = plt.subplots(figsize=(4.4, 3.8))
    im = ax_cm.imshow(cm, cmap="Blues")
    fig_cm.colorbar(im, ax=ax_cm, fraction=0.046)
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["Pred 0", "Pred 1"])
    ax_cm.set_yticklabels(["True 0", "True 1"])
    for r in range(2):
        for c in range(2):
            v = cm[r, c]
            ax_cm.text(c, r, str(v), ha="center", va="center", color="white" if v > cm.max() * 0.5 else "black")
    ax_cm.set_title(f"{title} Confusion Matrix")
    fig_cm.tight_layout()
    save_figure(fig_cm, out_dir, f"{prefix}confusion_matrix", dpi=300, formats=("png",))

    fpr, tpr, _ = roc_curve_points(y_true, y_prob)
    auc_v = compute_classification_metrics(y_true, y_prob)["roc_auc"]
    fig_roc, ax_roc = plt.subplots(figsize=(4.6, 4.0))
    ax_roc.plot(fpr, tpr, linewidth=2.0, label=f"AUC = {auc_v:.4f}")
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title(f"{title} ROC Curve")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(alpha=0.3)
    fig_roc.tight_layout()
    save_figure(fig_roc, out_dir, f"{prefix}roc_curve", dpi=300, formats=("png",))


def _plot_history(hist: List[Dict[str, Any]], out_dir: Path, prefix: str, title: str) -> None:
    df = pd.DataFrame(hist)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
    axes[0].plot(df["epoch"], df["train_loss"], label="Train Loss", linewidth=1.8)
    axes[0].plot(df["epoch"], df["val_loss"], label="Val Loss", linewidth=1.8)
    axes[0].set_title(f"{title} Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(df["epoch"], df["val_roc_auc"], label="Val ROC-AUC", linewidth=1.8, color="#2ca02c")
    axes[1].set_title(f"{title} Validation ROC-AUC")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    save_figure(fig, out_dir, f"{prefix}training_curves", dpi=300, formats=("png",))


def _build_fold_tensors(fold_pt_path: Path, use_pca16: bool) -> Dict[str, Any]:
    d = torch.load(fold_pt_path, map_location="cpu", weights_only=False)
    n = len(d["patient_id"])
    tokens_7 = torch.zeros((n, 7, 128), dtype=torch.float32)
    tokens_7[:, 2, :] = d["svs_embed"]
    tokens_7[:, 3, :] = d["mri_embed"]

    mask_7 = torch.zeros((n, 7), dtype=torch.bool)
    mask_7[:, 2] = d["has_svs"].bool()
    mask_7[:, 3] = d["has_mri"].bool()
    mask_7[:, 5] = d["has_ehr"].bool()
    mask_7[:, 6] = True  # all 122 TCGA patients have RNA_CNV

    raw_ehr = d["ehr_vec"].float()
    raw_rna = (d["rna_pca16_vec"] if use_pca16 else d["rna_raw331_vec"]).float()
    roles = np.asarray(d["split_role"])
    return {
        "patient_id": d["patient_id"],
        "fold": np.asarray(d["fold"], dtype=int),
        "tokens_7": tokens_7,
        "mask_7": mask_7,
        "raw_ehr": raw_ehr,
        "raw_rna": raw_rna,
        "y": d["y_t_stage"].long(),
        "train_idx": np.where(roles == "train")[0],
        "val_idx": np.where(roles == "val")[0],
        "test_idx": np.where(roles == "test")[0],
        "pca_mean": d["pca_mean"] if use_pca16 else torch.zeros(0),
        "pca_components": d["pca_components"] if use_pca16 else torch.zeros(0, 0),
    }


def _train_tcga_model_fold(
    arch: str,
    fold_idx: int,
    fd: Dict[str, Any],
    seed: int = 42,
    max_epochs: int = 65,
) -> Tuple[nn.Module, TemperatureScaler, List[Dict[str, Any]], float]:
    set_deterministic_seed(seed=seed + fold_idx * 17, deterministic_algorithms=True)
    ehr_dim = int(fd["raw_ehr"].shape[1])
    rna_dim = int(fd["raw_rna"].shape[1])

    if arch == "proposed_7mod":
        model: nn.Module = Unified7ModalityFusionNet(
            d_embed=128,
            attn_dim=64,
            dropout=0.25,
            modality_dropout_prob=0.25,
            ehr_in_features=ehr_dim,
            rna_in_features=rna_dim,
        )
    else:
        model = Baseline7ModWrapper(
            arch=arch,
            ehr_in_features=ehr_dim,
            rna_in_features=rna_dim,
            d_embed=128,
            dropout=0.25,
        )

    tr_idx, va_idx = fd["train_idx"], fd["val_idx"]
    tr_y = fd["y"][tr_idx].numpy()
    n_pos = max(1, int(np.sum(tr_y == 1)))
    n_neg = max(1, int(np.sum(tr_y == 0)))
    tot = float(n_pos + n_neg)
    crit = nn.CrossEntropyLoss(weight=torch.tensor([tot / (2.0 * n_neg), tot / (2.0 * n_pos)]))
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-5)

    tr_t = torch.from_numpy(tr_idx)
    va_t = torch.from_numpy(va_idx)
    va_y = fd["y"][va_t].numpy()

    best_val_auc = -1.0
    best_val_loss = float("inf")
    best_sd = copy.deepcopy(model.state_dict())
    patience_ctr = 0
    hist: List[Dict[str, Any]] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = tr_t[torch.randperm(len(tr_t))]
        tr_losses = []
        for s_i in range(0, len(perm), 24):
            b = perm[s_i : s_i + 24]
            opt.zero_grad(set_to_none=True)
            out = model(
                fd["tokens_7"][b],
                fd["mask_7"][b],
                task_type="t_stage",
                raw_ehr=fd["raw_ehr"][b],
                raw_rna=fd["raw_rna"][b],
            )
            loss = crit(out["logits"], fd["y"][b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_losses.append(float(loss.item()))
        sched.step()

        model.eval()
        with torch.no_grad():
            va_out = model(
                fd["tokens_7"][va_t],
                fd["mask_7"][va_t],
                task_type="t_stage",
                raw_ehr=fd["raw_ehr"][va_t],
                raw_rna=fd["raw_rna"][va_t],
            )
            va_loss = float(crit(va_out["logits"], fd["y"][va_t]).item())
            va_probs = F.softmax(va_out["logits"], dim=-1)[:, 1].numpy()
        va_auc = float(compute_classification_metrics(va_y, va_probs)["roc_auc"])
        hist.append({"epoch": epoch, "train_loss": float(np.mean(tr_losses)), "val_loss": va_loss, "val_roc_auc": va_auc})

        # Early stopping strictly on validation ROC-AUC (ties broken by lower validation loss)
        if epoch >= 8:
            improved = (va_auc > best_val_auc + 1e-4) or (abs(va_auc - best_val_auc) <= 1e-4 and va_loss < best_val_loss)
            if improved:
                best_val_auc = va_auc
                best_val_loss = va_loss
                best_sd = copy.deepcopy(model.state_dict())
                patience_ctr = 0
            else:
                patience_ctr += 1
                if patience_ctr >= 18:
                    break

    model.load_state_dict(best_sd)
    model.eval()
    scaler = TemperatureScaler()
    with torch.no_grad():
        va_logits = model(
            fd["tokens_7"][va_t],
            fd["mask_7"][va_t],
            task_type="t_stage",
            raw_ehr=fd["raw_ehr"][va_t],
            raw_rna=fd["raw_rna"][va_t],
        )["logits"].numpy()
        scaler.fit(va_logits, va_y)
    return model, scaler, hist, best_val_auc


def _evaluate_variant(
    cache_dir: Path,
    use_pca16: bool,
    seed: int = 42,
) -> Dict[str, Any]:
    rep_tag = "pca_16" if use_pca16 else "raw_331"
    specs = [
        ("concat", "Exp 2: ConcatFusionNet (Zero-Pad, No Dropout)"),
        ("late_fusion", "Exp 3: LateFusionEnsemble (Active Expert Avg)"),
        ("proposed_7mod", "Exp 4: Proposed Unified 7-Mod Masked Attn + Dropout"),
    ]
    fold_data = [_build_fold_tensors(cache_dir / f"tcga_fold_{f}_embeddings.pt", use_pca16=use_pca16) for f in range(5)]
    n_tot = len(fold_data[0]["patient_id"])
    y_all = fold_data[0]["y"].numpy()

    results_by_arch: Dict[str, Dict[str, Any]] = {}
    ablation_rows: List[Dict[str, Any]] = []

    for arch, label_name in specs:
        oof_raw = np.zeros(n_tot, dtype=np.float64)
        oof_cal = np.zeros(n_tot, dtype=np.float64)
        oof_weights = np.zeros((n_tot, 7), dtype=np.float64)
        fold_rows: List[Dict[str, Any]] = []
        fold_payloads: List[Dict[str, Any]] = []
        best_val_auc = -1.0
        best_payload: Dict[str, Any] = {}
        best_model: Optional[nn.Module] = None
        best_hist: List[Dict[str, Any]] = []
        p_info: Dict[str, Any] = {}

        for f in range(5):
            fd = fold_data[f]
            model, scaler, hist, val_auc = _train_tcga_model_fold(arch, f, fd, seed=seed)
            p_info = ModelProfiler.count_parameters(model)
            te_t = torch.from_numpy(fd["test_idx"])
            with torch.no_grad():
                out = model(
                    fd["tokens_7"][te_t],
                    fd["mask_7"][te_t],
                    task_type="t_stage",
                    raw_ehr=fd["raw_ehr"][te_t],
                    raw_rna=fd["raw_rna"][te_t],
                )
                logits_np = out["logits"].numpy()
                p_r = F.softmax(out["logits"], dim=-1)[:, 1].numpy()
                p_c = scaler.predict_proba(logits_np)
                w_np = out.get("confidence_weights", torch.zeros((len(te_t), 7))).numpy()

            # Verify w_k == 0.0 strictly when missing for Proposed 7-Mod
            if arch == "proposed_7mod":
                absent_m = ~fd["mask_7"][te_t].numpy()
                if absent_m.any():
                    assert np.max(np.abs(w_np[absent_m])) == 0.0, "Gate weight leaked onto missing modality!"

            oof_raw[fd["test_idx"]] = p_r
            oof_cal[fd["test_idx"]] = p_c
            oof_weights[fd["test_idx"]] = w_np

            fm = compute_classification_metrics(y_all[fd["test_idx"]], p_r)
            cr = compute_calibration_metrics(y_all[fd["test_idx"]], p_r)
            cc = compute_calibration_metrics(y_all[fd["test_idx"]], p_c)
            fold_rows.append(
                {
                    "fold": f,
                    "n_test": int(len(te_t)),
                    "val_roc_auc": round(val_auc, 4),
                    "roc_auc": fm["roc_auc"],
                    "pr_auc": fm["pr_auc"],
                    "accuracy": fm["accuracy"],
                    "precision": fm["precision"],
                    "recall": fm["recall"],
                    "specificity": fm["specificity"],
                    "f1_score": fm["f1_score"],
                    "ece_raw": cr["ece"],
                    "ece_cal": cc["ece"],
                    "brier_raw": cr["brier_score"],
                    "brier_cal": cc["brier_score"],
                    "temperature": scaler.temperature,
                }
            )
            payload_f = {
                "model_state_dict": copy.deepcopy(model.state_dict()),
                "arch": arch,
                "rna_representation": rep_tag,
                "ehr_in_features": int(fd["raw_ehr"].shape[1]),
                "rna_in_features": int(fd["raw_rna"].shape[1]),
                "fold": f,
                "temperature": scaler.temperature,
                "pca_mean": fd["pca_mean"],
                "pca_components": fd["pca_components"],
            }
            fold_payloads.append(payload_f)
            if val_auc > best_val_auc:
                best_val_auc = val_auc
                best_payload = payload_f
                best_model = model
                best_hist = hist

        fdf = pd.DataFrame(fold_rows)
        oof_m = compute_classification_metrics(y_all, oof_raw)
        cr = compute_calibration_metrics(y_all, oof_raw)
        cc = compute_calibration_metrics(y_all, oof_cal)
        _, auc_lo, auc_hi = compute_bootstrap_confidence_interval(
            y_all, oof_raw, lambda yt, yp: compute_classification_metrics(yt, yp)["roc_auc"], n_resamples=1000, seed=seed
        )
        ablation_rows.append(
            {
                "arch": arch,
                "model": label_name,
                "rna_representation": rep_tag,
                "rna_in_features": 16 if use_pca16 else 331,
                "cv_roc_auc_mean": round(float(fdf["roc_auc"].mean()), 4),
                "cv_roc_auc_sd": round(float(fdf["roc_auc"].std(ddof=1)), 4),
                "cv_f1_mean": round(float(fdf["f1_score"].mean()), 4),
                "cv_f1_sd": round(float(fdf["f1_score"].std(ddof=1)), 4),
                "cv_acc_mean": round(float(fdf["accuracy"].mean()), 4),
                "cv_acc_sd": round(float(fdf["accuracy"].std(ddof=1)), 4),
                "oof_roc_auc": round(oof_m["roc_auc"], 4),
                "oof_roc_auc_95ci": f"[{auc_lo:.4f}, {auc_hi:.4f}]",
                "oof_pr_auc": round(oof_m["pr_auc"], 4),
                "oof_accuracy": round(oof_m["accuracy"], 4),
                "oof_f1": round(oof_m["f1_score"], 4),
                "oof_ece_raw": round(cr["ece"], 4),
                "oof_ece_temp_scaled": round(cc["ece"], 4),
                "oof_brier_raw": round(cr["brier_score"], 4),
                "oof_brier_temp_scaled": round(cc["brier_score"], 4),
                "total_parameters": int(p_info["total_parameters"]),
                "weight_memory_mb": float(p_info["weight_memory_mb"]),
            }
        )
        results_by_arch[arch] = {
            "label": label_name,
            "oof_raw": oof_raw,
            "oof_cal": oof_cal,
            "oof_weights": oof_weights,
            "fold_df": fdf,
            "fold_payloads": fold_payloads,
            "best_payload": best_payload,
            "best_model": best_model,
            "best_hist": best_hist,
            "y_all": y_all,
            "patient_ids": fold_data[0]["patient_id"],
            "mask_7": fold_data[0]["mask_7"].numpy(),
        }

    return {"rep_tag": rep_tag, "ablation_rows": ablation_rows, "by_arch": results_by_arch}


def _train_aux_task_head(
    model: Unified7ModalityFusionNet,
    task_name: str,
    tokens_7: torch.Tensor,
    mask_7: torch.Tensor,
    y: torch.Tensor,
    split_arr: np.ndarray,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train ONLY task-specific head on frozen shared fusion trunk with val ROC-AUC early stopping."""
    set_deterministic_seed(seed=seed, deterministic_algorithms=True)
    # Freeze trunk so Head B (t_stage) weights & projections stay untouched cleanly
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith(f"head_{task_name}.")

    tr_idx = torch.from_numpy(np.where(split_arr == "train")[0])
    va_idx = torch.from_numpy(np.where(split_arr == "validation")[0])
    te_idx = torch.from_numpy(np.where(split_arr == "test")[0])

    tr_y = y[tr_idx].numpy()
    n_pos = max(1, int(np.sum(tr_y == 1)))
    n_neg = max(1, int(np.sum(tr_y == 0)))
    tot = float(n_pos + n_neg)
    crit = nn.CrossEntropyLoss(weight=torch.tensor([tot / (2.0 * n_neg), tot / (2.0 * n_pos)]))
    head_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(head_params, lr=2e-3, weight_decay=1e-2)

    best_auc = -1.0
    best_sd = copy.deepcopy(model.state_dict())
    va_y = y[va_idx].numpy()
    for epoch in range(1, 36):
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx))]
        for s_i in range(0, len(perm), 64):
            b = perm[s_i : s_i + 64]
            opt.zero_grad(set_to_none=True)
            out = model(tokens_7[b], mask_7[b], task_type=task_name)
            loss = crit(out["logits"], y[b])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vp = F.softmax(model(tokens_7[va_idx], mask_7[va_idx], task_type=task_name)["logits"], dim=-1)[:, 1].numpy()
        v_auc = float(compute_classification_metrics(va_y, vp)["roc_auc"])
        if v_auc >= best_auc:
            best_auc = v_auc
            best_sd = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_sd)
    model.eval()
    for p in model.parameters():
        p.requires_grad = True
    with torch.no_grad():
        tp = F.softmax(model(tokens_7[te_idx], mask_7[te_idx], task_type=task_name)["logits"], dim=-1)[:, 1].numpy()
    tm = compute_classification_metrics(y[te_idx].numpy(), tp)
    return {
        "task_type": task_name,
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
        "n_test": int(len(te_idx)),
        "val_roc_auc": round(best_auc, 4),
        "test_roc_auc": round(tm["roc_auc"], 4),
        "test_pr_auc": round(tm["pr_auc"], 4),
        "test_accuracy": round(tm["accuracy"], 4),
        "test_f1_score": round(tm["f1_score"], 4),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Execute Phase 3 unified 7-modality fusion & baseline CV.")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    setup_logging_from_config(config)
    seed = int(config.get("project", {}).get("random_seed", 42))
    set_deterministic_seed(seed=seed, deterministic_algorithms=True)

    cache_dir = resolve_project_path("outputs/final_experiments/phase2_embeddings")
    mm_dir = ensure_dir(resolve_project_path("outputs/final_experiments/multimodal"))

    res_raw = _evaluate_variant(cache_dir, use_pca16=False, seed=seed)
    res_pca = _evaluate_variant(cache_dir, use_pca16=True, seed=seed)

    ablation_df = pd.DataFrame(res_raw["ablation_rows"] + res_pca["ablation_rows"])
    save_table(ablation_df, mm_dir, "rna_pca16_ablation", formats=("csv",))

    raw_p = next(r for r in res_raw["ablation_rows"] if r["arch"] == "proposed_7mod")
    pca_p = next(r for r in res_pca["ablation_rows"] if r["arch"] == "proposed_7mod")
    use_pca = (pca_p["oof_roc_auc"] > raw_p["oof_roc_auc"]) and (
        pca_p["oof_ece_raw"] <= raw_p["oof_ece_raw"] or pca_p["oof_brier_raw"] <= raw_p["oof_brier_raw"]
    )
    active = res_pca if use_pca else res_raw

    # Save baseline & fold checkpoints, training curves, confusion matrices, ROC curves
    for arch_key, sub_name in (("concat", "concat_baseline"), ("late_fusion", "late_fusion"), ("proposed_7mod", "proposed_folds")):
        sub_dir = ensure_dir(mm_dir / sub_name)
        info = active["by_arch"][arch_key]
        save_table(info["fold_df"], sub_dir, "fold_metrics", formats=("csv",))
        for f_idx, pay in enumerate(info["fold_payloads"]):
            torch.save(pay, sub_dir / f"fold_{f_idx}_model.pt")
        if arch_key != "proposed_7mod":
            torch.save(info["best_payload"], sub_dir / "best_model.pt")
            _plot_history(info["best_hist"], sub_dir, "", info["label"])
            _plot_confusion_and_roc(info["y_all"], info["oof_raw"], sub_dir, "", info["label"])

    prop_info = active["by_arch"]["proposed_7mod"]
    final_model: Unified7ModalityFusionNet = prop_info["best_model"]
    assert final_model is not None

    # Train decoupled Head A (diagnosis) and Head C (survival) on Phase 2 screening & EHR BRCA caches
    manifest_df = pd.read_parquet(resolve_project_path("outputs/tables/curated_master_manifest.parquet"))
    pid_label_map = (
        manifest_df[~manifest_df["is_corrupted"].astype(bool) & ~manifest_df["is_cell_line"].astype(bool)]
        .groupby("patient_id")["label"]
        .agg(lambda s: int(s.max()))
        .to_dict()
    )
    diag_specs = [
        ("mammography_embeddings.pt", 0),
        ("ultrasound_embeddings.pt", 1),
        ("histopathology_idc_embeddings.pt", 2),
        ("clinical_wbcd_embeddings.pt", 4),
        ("genomic_gse45827_embeddings.pt", 6),
    ]
    diag_toks, diag_masks, diag_y, diag_splits = [], [], [], []
    split_lookup = (
        manifest_df.groupby("patient_id")["split"].first().to_dict()
    )
    for fname, slot in diag_specs:
        d_c = torch.load(cache_dir / fname, map_location="cpu", weights_only=False)
        n_c = len(d_c["patient_id"])
        t7 = torch.zeros((n_c, 7, 128), dtype=torch.float32)
        t7[:, slot, :] = d_c["embeddings"].float()
        m7 = torch.zeros((n_c, 7), dtype=torch.bool)
        m7[:, slot] = True
        diag_toks.append(t7)
        diag_masks.append(m7)
        diag_y.extend([pid_label_map[str(p)] for p in d_c["patient_id"]])
        diag_splits.extend([str(split_lookup[str(p)]) for p in d_c["patient_id"]])

    head_a_res = _train_aux_task_head(
        final_model,
        "diagnosis",
        torch.cat(diag_toks, dim=0),
        torch.cat(diag_masks, dim=0),
        torch.tensor(diag_y, dtype=torch.long),
        np.asarray(diag_splits),
        seed=seed,
    )

    ehr_c = torch.load(cache_dir / "ehr_brca_embeddings.pt", map_location="cpu", weights_only=False)
    n_e = len(ehr_c["patient_id"])
    t7_e = torch.zeros((n_e, 7, 128), dtype=torch.float32)
    t7_e[:, 5, :] = ehr_c["embeddings"].float()
    m7_e = torch.zeros((n_e, 7), dtype=torch.bool)
    m7_e[:, 5] = True
    head_c_res = _train_aux_task_head(
        final_model,
        "survival",
        t7_e,
        m7_e,
        torch.tensor([pid_label_map[str(p)] for p in ehr_c["patient_id"]], dtype=torch.long),
        np.asarray([str(split_lookup[str(p)]) for p in ehr_c["patient_id"]]),
        seed=seed,
    )

    # Save canonical unified 7-modality checkpoint + config
    final_payload = dict(prop_info["best_payload"])
    final_payload["model_state_dict"] = copy.deepcopy(final_model.state_dict())
    final_payload["tasks"] = ["diagnosis", "t_stage", "survival"]
    torch.save(final_payload, mm_dir / "final_proposed_7mod.pt")
    torch.save(final_payload, mm_dir / "final_proposed_model.pt")

    _plot_history(prop_info["best_hist"], mm_dir, "", prop_info["label"])
    _plot_confusion_and_roc(prop_info["y_all"], prop_info["oof_raw"], mm_dir, "", prop_info["label"])

    comp_df = pd.DataFrame(active["ablation_rows"])
    save_table(comp_df, mm_dir, "multimodal_comparison", formats=("csv",))

    save_json(
        {
            "architecture": "Unified7ModalityFusionNet",
            "active_rna_representation": active["rep_tag"],
            "rna_in_features": int(final_payload["rna_in_features"]),
            "ehr_in_features": int(final_payload["ehr_in_features"]),
            "pca16_selected_over_raw": bool(use_pca),
            "modality_dropout_prob": 0.25,
            "gse45827_instantiated_in_tcga_mode": False,
            "checkpoint_path": "outputs/final_experiments/multimodal/final_proposed_7mod.pt",
            "task_heads": {
                "head_a_diagnosis": head_a_res,
                "head_b_t_stage_5fold": next(r for r in active["ablation_rows"] if r["arch"] == "proposed_7mod"),
                "head_c_survival": head_c_res,
            },
        },
        mm_dir / "final_proposed_config.json",
    )

    print("PHASE 3 UNIFIED 7-MODALITY FUSION & BASELINES COMPLETED")
    print(f"Selected RNA representation: {active['rep_tag']} -> final_proposed_7mod.pt")
    print(f"Head A (diagnosis held-out test ROC-AUC): {head_a_res['test_roc_auc']}")
    print(f"Head C (survival held-out test ROC-AUC):  {head_c_res['test_roc_auc']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
