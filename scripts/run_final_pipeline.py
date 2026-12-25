"""Complete end-to-end training, evaluation, XAI, calibration, and profiling pipeline (Parts A-D)."""

from __future__ import annotations

import argparse
import copy
import json
import shutil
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

from src.calibration import TemperatureScaler, compute_calibration_metrics, reliability_curve_bins
from src.datasets.modality_loaders import _load_tcga_mri_t_stage_labels
from src.evaluation import (
    ModelProfiler,
    apply_ultrasound_noise,
    compute_bootstrap_confidence_interval,
    compute_classification_metrics,
    delong_roc_test,
    evaluate_modality_faithfulness,
    mcnemar_test,
    roc_curve_points,
)
from src.explainability import (
    GradCAM,
    GradCAMPlusPlus,
    compute_mc_dropout_uncertainty,
    compute_permutation_shap,
    find_target_vision_layer,
)
from src.models import (
    BreastCancerMultimodalFusionNetwork,
    ClinicalDiagnosticMLP,
    ConcatFusionNet,
    EHRExpertMLP,
    GenomicExpertNetwork,
    GenomicMicroarrayEncoder,
    HistopathologyClassifier,
    LateFusionEnsemble,
    MRIClassifier,
    MammographyClassifier,
    TCGAEHREncoder,
    UltrasoundClassifier,
)
from src.preprocessing.image import preprocess_modality_image
from src.preprocessing.tabular import TabularFeatureEncoder, load_clinical_wbcd_dataframe, load_ehr_brca_dataframe
from src.utils.config import load_config
from src.utils.export import save_figure, save_json, save_table
from src.utils.logging import setup_logging_from_config
from src.utils.paths import ensure_dir, resolve_project_path
from src.utils.reproducibility import get_device, set_deterministic_seed

TCGA_MODALITIES: Tuple[str, ...] = ("histopathology", "mri", "ehr", "rna_cnv")
VISION_SAMPLE_CAP: int = 16


def _extract_sd(ckpt_path: Path) -> Dict[str, torch.Tensor]:
    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        return payload["model_state_dict"]
    if isinstance(payload, dict) and "state_dict" in payload:
        return payload["state_dict"]
    return payload


def _plot_confusion_and_roc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    out_dir: Path,
    title_prefix: str,
) -> None:
    y_pred = (y_prob >= 0.5).astype(int)
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    cm = np.array([[tn, fp], [fn, tp]], dtype=int)

    fig_cm, ax_cm = plt.subplots(figsize=(4.4, 3.8))
    im = ax_cm.imshow(cm, cmap="Blues")
    fig_cm.colorbar(im, ax=ax_cm, fraction=0.046)
    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["Pred 0", "Pred 1"])
    ax_cm.set_yticklabels(["True 0", "True 1"])
    for r in range(2):
        for c in range(2):
            val = cm[r, c]
            ax_cm.text(c, r, str(val), ha="center", va="center", color="white" if val > cm.max() * 0.5 else "black")
    ax_cm.set_title(f"{title_prefix} Confusion Matrix")
    fig_cm.tight_layout()
    save_figure(fig_cm, out_dir, "confusion_matrix", dpi=300, formats=("png",))

    fpr, tpr, _ = roc_curve_points(y_true, y_prob)
    m = compute_classification_metrics(y_true, y_prob)
    fig_roc, ax_roc = plt.subplots(figsize=(4.6, 4.0))
    ax_roc.plot(fpr, tpr, linewidth=2.0, label=f"AUC = {m['roc_auc']:.4f}")
    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate")
    ax_roc.set_title(f"{title_prefix} ROC Curve")
    ax_roc.legend(loc="lower right")
    ax_roc.grid(alpha=0.3)
    fig_roc.tight_layout()
    save_figure(fig_roc, out_dir, "roc_curve", dpi=300, formats=("png",))


def _plot_history_df(hist_df: pd.DataFrame, out_dir: Path, title_prefix: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))
    ep = hist_df["epoch"]
    axes[0].plot(ep, hist_df["train_loss"], label="Train Loss", linewidth=1.8)
    axes[0].plot(ep, hist_df["val_loss"], label="Val Loss", linewidth=1.8)
    axes[0].set_title(f"{title_prefix} Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    if "val_roc_auc" in hist_df.columns:
        axes[1].plot(ep, hist_df["val_roc_auc"], label="Val ROC-AUC", linewidth=1.8)
    if "train_roc_auc" in hist_df.columns:
        axes[1].plot(ep, hist_df["train_roc_auc"], label="Train ROC-AUC", linewidth=1.8)
    axes[1].set_title(f"{title_prefix} Discrimination")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    save_figure(fig, out_dir, "training_curves", dpi=300, formats=("png",))


def _load_or_extract_tcga_vision(
    patient_ids: List[str],
    manifest_df: pd.DataFrame,
    config: Dict[str, Any],
    ckpt_dir: Path,
    cache_path: Path,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    if cache_path.exists():
        loaded = np.load(cache_path, allow_pickle=False)
        if list(loaded["patient_ids"]) == patient_ids:
            return {
                "histopathology": loaded["histopathology"].astype(np.float32),
                "mri": loaded["mri"].astype(np.float32),
                "has_histopathology": loaded["has_histopathology"].astype(bool),
                "has_mri": loaded["has_mri"].astype(bool),
            }

    histo_m = HistopathologyClassifier(in_channels=3, d_embed=128)
    histo_m.load_state_dict(_extract_sd(ckpt_dir / "histopathology" / "best_model.pt"), strict=True)
    histo_m.eval()

    mri_m = MRIClassifier(in_channels=1, d_embed=128)
    mri_m.load_state_dict(_extract_sd(ckpt_dir / "mri" / "best_model.pt"), strict=True)
    mri_m.eval()

    tcga_df = manifest_df[manifest_df["patient_id"].astype(str).isin(patient_ids)].copy()
    if "is_corrupted" in tcga_df.columns:
        tcga_df = tcga_df[~tcga_df["is_corrupted"].astype(bool)]

    n_pat = len(patient_ids)
    svs_emb = np.zeros((n_pat, 128), dtype=np.float32)
    mri_emb = np.zeros((n_pat, 128), dtype=np.float32)
    has_svs = np.zeros(n_pat, dtype=bool)
    has_mri = np.zeros(n_pat, dtype=bool)
    rng = np.random.RandomState(seed)

    for row_i, pid in enumerate(patient_ids):
        for mod, mod_net, out_arr, m_arr in (
            ("histopathology", histo_m, svs_emb, has_svs),
            ("mri", mri_m, mri_emb, has_mri),
        ):
            sub = tcga_df[(tcga_df["patient_id"] == pid) & (tcga_df["modality"] == mod)].sort_values("file_path")
            if sub.empty:
                continue
            n_avail = len(sub)
            if n_avail > VISION_SAMPLE_CAP:
                sel = np.linspace(0, n_avail - 1, num=VISION_SAMPLE_CAP, dtype=int)
                paths = [str(sub.iloc[int(j)]["file_path"]) for j in sel]
            else:
                perm = rng.permutation(n_avail)[:VISION_SAMPLE_CAP]
                paths = [str(sub.iloc[int(j)]["file_path"]) for j in sorted(perm.tolist())]
            tensors = []
            for rel_fp in paths:
                p = resolve_project_path(rel_fp)
                if p.exists():
                    try:
                        tensors.append(preprocess_modality_image(p, modality=mod, config=config, augment=False))
                    except Exception:
                        continue
            if tensors:
                with torch.no_grad():
                    z = mod_net.extract_features(torch.stack(tensors, dim=0))
                out_arr[row_i] = z.mean(dim=0).cpu().numpy().astype(np.float32)
                m_arr[row_i] = True

    ensure_dir(cache_path.parent)
    np.savez_compressed(
        cache_path,
        patient_ids=np.asarray(patient_ids),
        histopathology=svs_emb,
        mri=mri_emb,
        has_histopathology=has_svs,
        has_mri=has_mri,
    )
    return {"histopathology": svs_emb, "mri": mri_emb, "has_histopathology": has_svs, "has_mri": has_mri}


class TCGAUnimodalHead(nn.Module):
    """Lightweight classification head (with optional tabular encoder) for TCGA paired CV baselines."""

    def __init__(self, in_type: str, in_dim: int = 128, d_embed: int = 128, dropout: float = 0.25) -> None:
        super().__init__()
        self.in_type = in_type
        if in_type == "rna_cnv":
            self.encoder: Optional[nn.Module] = GenomicMicroarrayEncoder(in_features=in_dim, d_embed=d_embed, dropout=0.2)
        elif in_type == "ehr":
            self.encoder = TCGAEHREncoder(in_features=in_dim, d_embed=d_embed, dropout=0.15)
        else:
            self.encoder = None
        self.head = nn.Sequential(
            nn.Linear(d_embed, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x) if self.encoder is not None else x
        return self.head(z)


class TCGAPairOrMultiWrapper(nn.Module):
    """Configurable N-modality wrapper (dual-modal or 4-modality TCGA fusion)."""

    def __init__(
        self,
        modalities: Tuple[str, ...],
        fusion_type: str,
        ehr_in_features: int,
        rna_in_features: int = 331,
        d_embed: int = 128,
        dropout: float = 0.25,
        modality_dropout_prob: float = 0.25,
    ) -> None:
        super().__init__()
        self.modalities = modalities
        self.fusion_type = fusion_type
        self.ehr_encoder = (
            TCGAEHREncoder(in_features=ehr_in_features, d_embed=d_embed, dropout=0.15)
            if "ehr" in modalities
            else None
        )
        self.rna_encoder = (
            GenomicMicroarrayEncoder(in_features=rna_in_features, d_embed=d_embed, dropout=0.2)
            if "rna_cnv" in modalities
            else None
        )
        k = len(modalities)
        eff_drop = float(modality_dropout_prob) if fusion_type == "proposed_masked" else 0.0
        if fusion_type == "concat":
            self.fusion_head: nn.Module = ConcatFusionNet(num_modalities=k, d_embed=d_embed, hidden_dim=128, dropout=dropout)
        elif fusion_type == "late_fusion":
            self.fusion_head = LateFusionEnsemble(num_modalities=k, d_embed=d_embed, dropout=dropout)
        elif fusion_type == "proposed_masked":
            self.fusion_head = BreastCancerMultimodalFusionNetwork(
                d_embed=d_embed,
                num_heads=4,
                num_layers=2,
                d_ff=256,
                num_classes=2,
                num_subtypes=6,
                dropout=dropout,
                load_pretrained_experts=False,
                num_modalities=k,
                modality_dropout_prob=eff_drop,
            )
        else:
            raise ValueError(f"Unsupported fusion_type: {fusion_type!r}")

    def forward(
        self,
        inputs_by_mod: Dict[str, torch.Tensor],
        modality_mask: torch.Tensor,
    ) -> Dict[str, Any]:
        toks = []
        for mod in self.modalities:
            if mod in ("histopathology", "mri"):
                toks.append(inputs_by_mod[mod])
            elif mod == "ehr":
                assert self.ehr_encoder is not None
                toks.append(self.ehr_encoder(inputs_by_mod["ehr"]))
            elif mod == "rna_cnv":
                assert self.rna_encoder is not None
                toks.append(self.rna_encoder(inputs_by_mod["rna_cnv"]))
        stacked = torch.stack(toks, dim=1)
        if self.fusion_type == "proposed_masked":
            return self.fusion_head.forward_from_latent(stacked, modality_mask)
        zeroed = stacked * modality_mask.float().unsqueeze(-1)
        return self.fusion_head.forward_from_latent(zeroed, modality_mask)


def _prepare_tcga_fold_tensors(
    f: int,
    folds: np.ndarray,
    active_subset_mask: np.ndarray,
    rna_aligned: pd.DataFrame,
    rna_cols: List[str],
    ehr_aligned: pd.DataFrame,
    ehr_num_cols: List[str],
    ehr_cat_cols: List[str],
    ehr_cols: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor]:
    val_fold = (f + 1) % 5
    eligible_idx = np.where(active_subset_mask)[0]
    test_idx = eligible_idx[folds[eligible_idx] == f]
    val_idx = eligible_idx[folds[eligible_idx] == val_fold]
    train_idx = eligible_idx[(folds[eligible_idx] != f) & (folds[eligible_idx] != val_fold)]

    # Fit RNA scaler strictly on train_idx only
    rna_enc = TabularFeatureEncoder(name=f"rna_f{f}", numeric_cols=rna_cols)
    rna_enc.fit(rna_aligned.iloc[train_idx][rna_cols])
    rna_t = torch.from_numpy(rna_enc.transform(rna_aligned[rna_cols]))

    # Fit EHR encoder strictly on train_idx valid EHR rows only
    tr_ehr = ehr_aligned.iloc[train_idx]
    tr_ehr_valid = tr_ehr[tr_ehr["Age"].notna()]
    ehr_enc = TabularFeatureEncoder(
        name=f"ehr_f{f}",
        numeric_cols=[c for c in ehr_num_cols if c in ehr_cols],
        categorical_cols=[c for c in ehr_cat_cols if c in ehr_cols],
        add_missing_indicators=True,
    )
    if tr_ehr_valid.empty:
        ehr_enc.fit(ehr_aligned[ehr_aligned["Age"].notna()].iloc[:1][ehr_cols])
    else:
        ehr_enc.fit(tr_ehr_valid[ehr_cols])
    ehr_t = torch.from_numpy(ehr_enc.transform(ehr_aligned[ehr_cols].fillna(0.0)))
    return train_idx, val_idx, test_idx, rna_t, ehr_t


def _fit_transform_pca(
    rna_t: torch.Tensor,
    train_idx: np.ndarray,
    n_components: int = 16,
) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Fit exact SVD PCA strictly on train_idx and project all rows into n_components."""
    x_np = rna_t.numpy().astype(np.float64)
    x_tr = x_np[train_idx]
    mu = np.mean(x_tr, axis=0, keepdims=True)
    centered_tr = x_tr - mu
    _, _, vt = np.linalg.svd(centered_tr, full_matrices=False)
    k = min(int(n_components), vt.shape[0])
    comps = vt[:k]
    proj = ((x_np - mu) @ comps.T).astype(np.float32)
    return torch.from_numpy(proj), mu.reshape(-1).astype(np.float32), comps.astype(np.float32)


def run_part_a_unimodal(
    config: Dict[str, Any],
    out_root: Path,
    tcga_context: Dict[str, Any],
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Package 7 Phase 3 experts + train/evaluate TCGA CV unimodal experts cleanly into Part A."""
    uni_dir = ensure_dir(out_root / "unimodal")
    ckpt_root = resolve_project_path("outputs/checkpoints/phase3")
    res_root = resolve_project_path("outputs/phase3")

    phase3_map = [
        ("mammography", "mammography", "CBIS-DDSM Mammography"),
        ("ultrasound", "ultrasound", "BUSI Ultrasound"),
        ("histopathology", "histopathology_idc", "Histopathology IDC"),
        ("mri", "mri", "TCGA Breast MRI (Slices)"),
        ("clinical", "clinical_wbcd", "Clinical WBCD"),
        ("ehr", "ehr_brca", "EHR BRCA"),
        ("genomic", "genomic_gse45827", "Genomic GSE45827"),
    ]
    master_rows: List[Dict[str, Any]] = []

    for src_mod, dst_name, display_name in phase3_map:
        dst_dir = ensure_dir(uni_dir / dst_name)
        ckpt_src = ckpt_root / src_mod / "best_model.pt"
        hist_src = ckpt_root / src_mod / "training_history.csv"
        pred_src = res_root / src_mod / "test_predictions.parquet"
        p3_json = json.loads((res_root / src_mod / "phase3_result.json").read_text(encoding="utf-8"))

        shutil.copy2(ckpt_src, dst_dir / "best_model.pt")
        shutil.copy2(hist_src, dst_dir / "training_history.csv")
        shutil.copy2(pred_src, dst_dir / "test_predictions.parquet")

        pred_df = pd.read_parquet(pred_src)
        yt = pred_df["y_true"].to_numpy(dtype=np.int64)
        yp = pred_df["prob_pos"].to_numpy(dtype=np.float64)
        m = compute_classification_metrics(yt, yp)
        cal = compute_calibration_metrics(yt, yp)
        hist_df = pd.read_csv(hist_src)
        _plot_history_df(hist_df, dst_dir, display_name)
        _plot_confusion_and_roc(yt, yp, dst_dir, display_name)

        rec = {
            "track": "Part A (Unimodal Screening / Benchmark)",
            "model_id": dst_name,
            "display_name": display_name,
            "cohort": src_mod,
            "n_eval": int(len(yt)),
            "evaluation_protocol": "Held-Out Patient-Disjoint Test Split",
            "accuracy": round(m["accuracy"], 4),
            "balanced_accuracy": round(m["balanced_accuracy"], 4),
            "precision": round(m["precision"], 4),
            "recall_sensitivity": round(m["recall"], 4),
            "specificity": round(m["specificity"], 4),
            "f1_score": round(m["f1_score"], 4),
            "roc_auc": round(m["roc_auc"], 4),
            "pr_auc": round(m["pr_auc"], 4),
            "brier_score": round(cal["brier_score"], 4),
            "ece": round(cal["ece"], 4),
            "total_parameters": int(p3_json["total_parameters"]),
            "weight_memory_mb": float(p3_json["weight_memory_mb"]),
            "checkpoint_path": str((dst_dir / "best_model.pt").relative_to(ROOT_DIR)),
        }
        save_json(rec, dst_dir / "metrics.json")
        save_table(pd.DataFrame([rec]), dst_dir, "metrics", formats=("csv",))
        master_rows.append(rec)

    # Now train & evaluate TCGA paired unimodal baselines (5-fold CV, T1 vs T2+) for apples-to-apples comparison
    folds = tcga_context["folds"]
    y_all = tcga_context["y_all"]
    labels_t = tcga_context["labels_t"]
    svs_t = tcga_context["svs_t"]
    mri_t = tcga_context["mri_t"]
    has_svs = tcga_context["has_svs"]
    has_mri = tcga_context["has_mri"]
    has_ehr = tcga_context["has_ehr"]
    has_rna = tcga_context["has_rna"]

    tcga_uni_specs = [
        ("tcga_mri", "TCGA Breast MRI (Patient T-Stage)", "mri", has_mri),
        ("tcga_svs", "TCGA Histopathology SVS (Patient T-Stage)", "svs", has_svs),
        ("tcga_rna_cnv_331", "TCGA RNA_CNV-331 (Patient T-Stage)", "rna_cnv", has_rna),
        ("tcga_ehr_33", "TCGA EHR-33 (Patient T-Stage)", "ehr", has_ehr),
    ]

    for dst_name, display_name, mod_key, elig_mask in tcga_uni_specs:
        dst_dir = ensure_dir(uni_dir / dst_name)
        elig_indices = np.where(elig_mask)[0]
        oof_probs = np.full(len(y_all), np.nan, dtype=np.float64)
        hist_rows: List[Dict[str, Any]] = []
        fold_rows: List[Dict[str, Any]] = []
        best_overall_auc = -1.0
        best_ckpt_state: Dict[str, Any] = {}
        param_count = 0
        weight_mb = 0.0

        for f in range(5):
            train_idx, val_idx, test_idx, rna_t, ehr_t = _prepare_tcga_fold_tensors(
                f,
                folds,
                elig_mask,
                tcga_context["rna_aligned"],
                tcga_context["rna_cols"],
                tcga_context["ehr_aligned"],
                tcga_context["ehr_num_cols"],
                tcga_context["ehr_cat_cols"],
                tcga_context["ehr_cols"],
            )
            x_full = {"mri": mri_t, "svs": svs_t, "rna_cnv": rna_t, "ehr": ehr_t}[mod_key]
            set_deterministic_seed(seed=seed + f * 13, deterministic_algorithms=True)
            model = TCGAUnimodalHead(in_type=mod_key, in_dim=int(x_full.shape[1]), d_embed=128, dropout=0.25)
            p_info = ModelProfiler.count_parameters(model)
            param_count = p_info["total_parameters"]
            weight_mb = p_info["weight_memory_mb"]

            tr_y = y_all[train_idx]
            n_pos = max(1, int(np.sum(tr_y == 1)))
            n_neg = max(1, int(np.sum(tr_y == 0)))
            tot = float(n_pos + n_neg)
            crit = nn.CrossEntropyLoss(weight=torch.tensor([tot / (2.0 * n_neg), tot / (2.0 * n_pos)]))
            opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-2)
            tr_t = torch.from_numpy(train_idx)
            va_t = torch.from_numpy(val_idx)
            te_t = torch.from_numpy(test_idx)

            best_vl = float("inf")
            best_sd = copy.deepcopy(model.state_dict())
            for epoch in range(1, 51):
                model.train()
                perm = tr_t[torch.randperm(len(tr_t))]
                tr_losses = []
                for s_i in range(0, len(perm), 24):
                    b = perm[s_i : s_i + 24]
                    opt.zero_grad(set_to_none=True)
                    loss = crit(model(x_full[b]), labels_t[b])
                    loss.backward()
                    opt.step()
                    tr_losses.append(float(loss.item()))
                model.eval()
                with torch.no_grad():
                    va_logits = model(x_full[va_t])
                    va_loss = float(crit(va_logits, labels_t[va_t]).item())
                    va_p = F.softmax(va_logits, dim=-1)[:, 1].numpy()
                va_auc = compute_classification_metrics(y_all[val_idx], va_p)["roc_auc"]
                if f == 0:
                    hist_rows.append({"epoch": epoch, "train_loss": float(np.mean(tr_losses)), "val_loss": va_loss, "val_roc_auc": va_auc})
                if epoch >= 8 and va_loss < best_vl:
                    best_vl = va_loss
                    best_sd = copy.deepcopy(model.state_dict())

            model.load_state_dict(best_sd)
            model.eval()
            with torch.no_grad():
                te_probs = F.softmax(model(x_full[te_t]), dim=-1)[:, 1].numpy()
            oof_probs[test_idx] = te_probs
            fm = compute_classification_metrics(y_all[test_idx], te_probs)
            fold_rows.append({"fold": f, "n_test": int(len(test_idx)), **{k: fm[k] for k in ("roc_auc", "pr_auc", "accuracy", "f1_score")}})
            if fm["roc_auc"] > best_overall_auc:
                best_overall_auc = fm["roc_auc"]
                best_ckpt_state = {"model_state_dict": best_sd, "in_type": mod_key, "in_dim": int(x_full.shape[1]), "fold": f}

        torch.save(best_ckpt_state, dst_dir / "best_model.pt")
        yt_e = y_all[elig_indices]
        yp_e = oof_probs[elig_indices]
        m = compute_classification_metrics(yt_e, yp_e)
        cal = compute_calibration_metrics(yt_e, yp_e)
        folds_df = pd.DataFrame(fold_rows)
        save_table(folds_df, dst_dir, "fold_metrics", formats=("csv",))
        pd.DataFrame(
            {
                "patient_id": np.asarray(tcga_context["patient_ids"])[elig_indices],
                "fold": folds[elig_indices],
                "y_true": yt_e,
                "prob_pos": yp_e,
            }
        ).to_parquet(dst_dir / "oof_predictions.parquet", index=False)

        _plot_history_df(pd.DataFrame(hist_rows), dst_dir, display_name)
        _plot_confusion_and_roc(yt_e, yp_e, dst_dir, display_name)

        rec = {
            "track": "Part A (TCGA Unimodal CV Baseline)",
            "model_id": dst_name,
            "display_name": display_name,
            "cohort": f"TCGA-BRCA (n={len(elig_indices)})",
            "n_eval": int(len(elig_indices)),
            "evaluation_protocol": "5-Fold Patient-Disjoint CV (T1 vs T2+)",
            "accuracy": round(m["accuracy"], 4),
            "balanced_accuracy": round(m["balanced_accuracy"], 4),
            "precision": round(m["precision"], 4),
            "recall_sensitivity": round(m["recall"], 4),
            "specificity": round(m["specificity"], 4),
            "f1_score": round(m["f1_score"], 4),
            "roc_auc": round(m["roc_auc"], 4),
            "pr_auc": round(m["pr_auc"], 4),
            "cv_roc_auc_mean_sd": f"{folds_df['roc_auc'].mean():.4f} ± {folds_df['roc_auc'].std(ddof=1):.4f}",
            "brier_score": round(cal["brier_score"], 4),
            "ece": round(cal["ece"], 4),
            "total_parameters": int(param_count),
            "weight_memory_mb": float(weight_mb),
            "checkpoint_path": str((dst_dir / "best_model.pt").relative_to(ROOT_DIR)),
        }
        save_json(rec, dst_dir / "metrics.json")
        save_table(pd.DataFrame([rec]), dst_dir, "metrics", formats=("csv",))
        master_rows.append(rec)

    save_table(pd.DataFrame(master_rows), uni_dir, "unimodal_summary", formats=("csv",))
    return master_rows


def _train_tcga_fusion_model(
    modalities: Tuple[str, ...],
    fusion_type: str,
    fold_idx: int,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    inputs_full: Dict[str, torch.Tensor],
    mask_full: torch.Tensor,
    labels_t: torch.Tensor,
    seed: int = 42,
    max_epochs: int = 55,
    capture_history: bool = False,
) -> Tuple[TCGAPairOrMultiWrapper, TemperatureScaler, List[Dict[str, Any]], float]:
    set_deterministic_seed(seed=seed + fold_idx * 17, deterministic_algorithms=True)
    ehr_dim = int(inputs_full["ehr"].shape[1])
    rna_dim = int(inputs_full["rna_cnv"].shape[1])
    model = TCGAPairOrMultiWrapper(
        modalities=modalities,
        fusion_type=fusion_type,
        ehr_in_features=ehr_dim,
        rna_in_features=rna_dim,
        d_embed=128,
        dropout=0.25,
        modality_dropout_prob=0.25 if len(modalities) == 4 else 0.15,
    )

    tr_y = labels_t[train_idx].numpy()
    n_pos = max(1, int(np.sum(tr_y == 1)))
    n_neg = max(1, int(np.sum(tr_y == 0)))
    tot = float(n_pos + n_neg)
    crit = nn.CrossEntropyLoss(weight=torch.tensor([tot / (2.0 * n_neg), tot / (2.0 * n_pos)]))
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=1e-5)

    tr_t = torch.from_numpy(train_idx)
    va_t = torch.from_numpy(val_idx)
    best_vl = float("inf")
    best_sd = copy.deepcopy(model.state_dict())
    patience_ctr = 0
    hist: List[Dict[str, Any]] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = tr_t[torch.randperm(len(tr_t))]
        tr_losses = []
        for s_i in range(0, len(perm), 24):
            b = perm[s_i : s_i + 24]
            b_inp = {k: v[b] for k, v in inputs_full.items()}
            opt.zero_grad(set_to_none=True)
            out = model(b_inp, mask_full[b])
            loss = crit(out["logits"], labels_t[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_losses.append(float(loss.item()))
        sched.step()

        model.eval()
        with torch.no_grad():
            va_inp = {k: v[va_t] for k, v in inputs_full.items()}
            va_out = model(va_inp, mask_full[va_t])
            va_loss = float(crit(va_out["logits"], labels_t[va_t]).item())
            va_probs = F.softmax(va_out["logits"], dim=-1)[:, 1].numpy()

        if capture_history:
            va_auc = compute_classification_metrics(labels_t[va_t].numpy(), va_probs)["roc_auc"]
            hist.append(
                {"epoch": epoch, "train_loss": float(np.mean(tr_losses)), "val_loss": va_loss, "val_roc_auc": va_auc}
            )

        if epoch >= 8:
            if va_loss < best_vl - 1e-4:
                best_vl = va_loss
                best_sd = copy.deepcopy(model.state_dict())
                patience_ctr = 0
            else:
                patience_ctr += 1
                if patience_ctr >= 15:
                    break

    model.load_state_dict(best_sd)
    model.eval()
    scaler = TemperatureScaler()
    with torch.no_grad():
        va_inp = {k: v[va_t] for k, v in inputs_full.items()}
        va_logits = model(va_inp, mask_full[va_t])["logits"].numpy()
        scaler.fit(va_logits, labels_t[va_t].numpy())
    return model, scaler, hist, best_vl


def run_part_b_dual_modal(
    out_root: Path,
    tcga_context: Dict[str, Any],
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Train & 5-fold CV evaluate all 6 genuine paired TCGA dual-modal combinations."""
    dual_dir = ensure_dir(out_root / "dual_modal")
    folds = tcga_context["folds"]
    y_all = tcga_context["y_all"]
    labels_t = tcga_context["labels_t"]
    svs_t = tcga_context["svs_t"]
    mri_t = tcga_context["mri_t"]
    has_svs = tcga_context["has_svs"]
    has_mri = tcga_context["has_mri"]
    has_ehr = tcga_context["has_ehr"]
    has_rna = tcga_context["has_rna"]

    pairs_spec: List[Tuple[str, str, Tuple[str, str], np.ndarray]] = [
        ("mri_rna_cnv", "Dual: MRI + RNA_CNV (331)", ("mri", "rna_cnv"), has_mri & has_rna),
        ("mri_histopathology", "Dual: MRI + Histopathology (SVS)", ("mri", "histopathology"), has_mri & has_svs),
        ("histopathology_rna_cnv", "Dual: Histopathology (SVS) + RNA_CNV (331)", ("histopathology", "rna_cnv"), has_svs & has_rna),
        ("mri_ehr", "Dual: MRI + EHR (33)", ("mri", "ehr"), has_mri & has_ehr),
        ("histopathology_ehr", "Dual: Histopathology (SVS) + EHR (33)", ("histopathology", "ehr"), has_svs & has_ehr),
        ("rna_cnv_ehr", "Dual: RNA_CNV (331) + EHR (33)", ("rna_cnv", "ehr"), has_rna & has_ehr),
    ]

    rows: List[Dict[str, Any]] = []
    oof_store: Dict[str, Dict[str, Any]] = {}

    for pair_id, display_name, mods_pair, elig_mask in pairs_spec:
        p_dir = ensure_dir(dual_dir / pair_id)
        elig_indices = np.where(elig_mask)[0]
        oof_probs = np.full(len(y_all), np.nan, dtype=np.float64)
        fold_rows: List[Dict[str, Any]] = []
        hist_f0: List[Dict[str, Any]] = []
        best_auc = -1.0
        best_payload: Dict[str, Any] = {}
        param_count = 0
        weight_mb = 0.0

        for f in range(5):
            train_idx, val_idx, test_idx, rna_t, ehr_t = _prepare_tcga_fold_tensors(
                f,
                folds,
                elig_mask,
                tcga_context["rna_aligned"],
                tcga_context["rna_cols"],
                tcga_context["ehr_aligned"],
                tcga_context["ehr_num_cols"],
                tcga_context["ehr_cat_cols"],
                tcga_context["ehr_cols"],
            )
            inputs_full = {"histopathology": svs_t, "mri": mri_t, "ehr": ehr_t, "rna_cnv": rna_t}
            pair_mask = torch.ones((len(y_all), 2), dtype=torch.bool)
            model, scaler, hist, _ = _train_tcga_fusion_model(
                modalities=mods_pair,
                fusion_type="proposed_masked",
                fold_idx=f,
                train_idx=train_idx,
                val_idx=val_idx,
                inputs_full=inputs_full,
                mask_full=pair_mask,
                labels_t=labels_t,
                seed=seed,
                capture_history=(f == 0),
            )
            if f == 0:
                hist_f0 = hist
            p_info = ModelProfiler.count_parameters(model)
            param_count = p_info["total_parameters"]
            weight_mb = p_info["weight_memory_mb"]

            te_t = torch.from_numpy(test_idx)
            with torch.no_grad():
                te_inp = {k: v[te_t] for k, v in inputs_full.items()}
                te_probs = F.softmax(model(te_inp, pair_mask[te_t])["logits"], dim=-1)[:, 1].numpy()
            oof_probs[test_idx] = te_probs
            fm = compute_classification_metrics(y_all[test_idx], te_probs)
            fold_rows.append(
                {
                    "fold": f,
                    "n_test": int(len(test_idx)),
                    "roc_auc": fm["roc_auc"],
                    "pr_auc": fm["pr_auc"],
                    "accuracy": fm["accuracy"],
                    "f1_score": fm["f1_score"],
                    "temperature": scaler.temperature,
                }
            )
            if fm["roc_auc"] > best_auc:
                best_auc = fm["roc_auc"]
                best_payload = {
                    "model_state_dict": copy.deepcopy(model.state_dict()),
                    "modalities": list(mods_pair),
                    "ehr_in_features": int(ehr_t.shape[1]),
                    "rna_in_features": int(rna_t.shape[1]),
                    "fold": f,
                    "temperature": scaler.temperature,
                }

        torch.save(best_payload, p_dir / "best_model.pt")
        yt_e = y_all[elig_indices]
        yp_e = oof_probs[elig_indices]
        m = compute_classification_metrics(yt_e, yp_e)
        cal = compute_calibration_metrics(yt_e, yp_e)
        fdf = pd.DataFrame(fold_rows)
        save_table(fdf, p_dir, "fold_metrics", formats=("csv",))
        pd.DataFrame(
            {
                "patient_id": np.asarray(tcga_context["patient_ids"])[elig_indices],
                "fold": folds[elig_indices],
                "y_true": yt_e,
                "prob_pos": yp_e,
            }
        ).to_parquet(p_dir / "oof_predictions.parquet", index=False)
        _plot_history_df(pd.DataFrame(hist_f0), p_dir, display_name)
        _plot_confusion_and_roc(yt_e, yp_e, p_dir, display_name)

        rec = {
            "track": "Part B (Dual-Modal 5-Fold CV)",
            "model_id": pair_id,
            "display_name": display_name,
            "cohort": f"TCGA-BRCA Paired (n={len(elig_indices)})",
            "n_eval": int(len(elig_indices)),
            "evaluation_protocol": "5-Fold Patient-Disjoint CV (T1 vs T2+)",
            "accuracy": round(m["accuracy"], 4),
            "balanced_accuracy": round(m["balanced_accuracy"], 4),
            "precision": round(m["precision"], 4),
            "recall_sensitivity": round(m["recall"], 4),
            "specificity": round(m["specificity"], 4),
            "f1_score": round(m["f1_score"], 4),
            "roc_auc": round(m["roc_auc"], 4),
            "pr_auc": round(m["pr_auc"], 4),
            "cv_roc_auc_mean_sd": f"{fdf['roc_auc'].mean():.4f} ± {fdf['roc_auc'].std(ddof=1):.4f}",
            "cv_f1_mean_sd": f"{fdf['f1_score'].mean():.4f} ± {fdf['f1_score'].std(ddof=1):.4f}",
            "brier_score": round(cal["brier_score"], 4),
            "ece": round(cal["ece"], 4),
            "total_parameters": int(param_count),
            "weight_memory_mb": float(weight_mb),
            "checkpoint_path": str((p_dir / "best_model.pt").relative_to(ROOT_DIR)),
        }
        save_json(rec, p_dir / "metrics.json")
        save_table(pd.DataFrame([rec]), p_dir, "metrics", formats=("csv",))
        rows.append(rec)
        oof_store[pair_id] = {"elig_indices": elig_indices, "y_true": yt_e, "probs": yp_e, "display_name": display_name}

    save_table(pd.DataFrame(rows), dual_dir, "dual_modal_summary", formats=("csv",))
    return rows, oof_store


def _run_part_c_variant(
    tcga_context: Dict[str, Any],
    use_pca16: bool,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run 5-fold CV for Concat, LateFusion, and Proposed Masked Attn with either raw-331 or PCA-16 RNA_CNV."""
    folds = tcga_context["folds"]
    y_all = tcga_context["y_all"]
    labels_t = tcga_context["labels_t"]
    svs_t = tcga_context["svs_t"]
    mri_t = tcga_context["mri_t"]
    mask_full = torch.from_numpy(tcga_context["mask_np"])
    all_elig = np.ones(len(y_all), dtype=bool)
    rep_tag = "pca_16" if use_pca16 else "raw_331"

    specs = [
        ("concat_baseline", "concat", f"Exp 2: ConcatFusionNet ({rep_tag})"),
        ("late_fusion", "late_fusion", f"Exp 3: LateFusionEnsemble ({rep_tag})"),
        ("proposed_final", "proposed_masked", f"Exp 4: Proposed Masked Attn + Dropout ({rep_tag})"),
    ]

    trained_folds: Dict[str, List[Dict[str, Any]]] = {k: [] for k, _, _ in specs}
    oof_raw: Dict[str, np.ndarray] = {k: np.zeros(len(y_all), dtype=np.float64) for k, _, _ in specs}
    oof_cal: Dict[str, np.ndarray] = {k: np.zeros(len(y_all), dtype=np.float64) for k, _, _ in specs}
    oof_weights: Dict[str, np.ndarray] = {k: np.zeros((len(y_all), 4), dtype=np.float64) for k, _, _ in specs}
    oof_mc_vars: Dict[str, np.ndarray] = {
        k: np.zeros(len(y_all), dtype=np.float64)
        for k in ("mc_mean_prob", "mc_std", "mc_variance", "predictive_entropy", "mutual_information")
    }
    fold_rows_by_key: Dict[str, List[Dict[str, Any]]] = {k: [] for k, _, _ in specs}
    hist_by_key: Dict[str, List[Dict[str, Any]]] = {k: [] for k, _, _ in specs}
    best_payload_by_key: Dict[str, Dict[str, Any]] = {}
    fold_payloads_by_key: Dict[str, List[Dict[str, Any]]] = {k: [] for k, _, _ in specs}
    params_by_key: Dict[str, Tuple[int, float]] = {}

    for key, ftype, _display_name in specs:
        best_auc = -1.0
        for f in range(5):
            train_idx, val_idx, test_idx, rna_t_raw, ehr_t = _prepare_tcga_fold_tensors(
                f,
                folds,
                all_elig,
                tcga_context["rna_aligned"],
                tcga_context["rna_cols"],
                tcga_context["ehr_aligned"],
                tcga_context["ehr_num_cols"],
                tcga_context["ehr_cat_cols"],
                tcga_context["ehr_cols"],
            )
            if use_pca16:
                rna_t, pca_mu, pca_comp = _fit_transform_pca(rna_t_raw, train_idx, n_components=16)
            else:
                rna_t, pca_mu, pca_comp = rna_t_raw, np.zeros(0, dtype=np.float32), np.zeros((0, 0), dtype=np.float32)

            inputs_full = {"histopathology": svs_t, "mri": mri_t, "ehr": ehr_t, "rna_cnv": rna_t}
            model, scaler, hist, _ = _train_tcga_fusion_model(
                modalities=TCGA_MODALITIES,
                fusion_type=ftype,
                fold_idx=f,
                train_idx=train_idx,
                val_idx=val_idx,
                inputs_full=inputs_full,
                mask_full=mask_full,
                labels_t=labels_t,
                seed=seed,
                capture_history=(f == 0),
            )
            if f == 0:
                hist_by_key[key] = hist
            p_info = ModelProfiler.count_parameters(model)
            params_by_key[key] = (int(p_info["total_parameters"]), float(p_info["weight_memory_mb"]))

            te_t = torch.from_numpy(test_idx)
            te_inp = {m_k: v[te_t] for m_k, v in inputs_full.items()}
            te_mask = mask_full[te_t]
            with torch.no_grad():
                out = model(te_inp, te_mask)
                logits_np = out["logits"].numpy()
                probs_r = F.softmax(out["logits"], dim=-1)[:, 1].numpy()
                probs_c = scaler.predict_proba(logits_np)
                cw = out.get("confidence_weights", torch.zeros((len(test_idx), 4))).numpy()

            oof_raw[key][test_idx] = probs_r
            oof_cal[key][test_idx] = probs_c
            oof_weights[key][test_idx] = cw

            if key == "proposed_final":
                mc = compute_mc_dropout_uncertainty(
                    lambda m=model, inp=te_inp, mk=te_mask: F.softmax(m(inp, mk)["logits"], dim=-1)[:, 1].numpy(),
                    model=model,
                    n_passes=20,
                    seed=seed + f,
                )
                for mk_key, mk_val in mc.items():
                    oof_mc_vars[mk_key][test_idx] = mk_val

            trained_folds[key].append(
                {"fold": f, "test_idx": test_idx, "model": model, "scaler": scaler, "inputs_full": inputs_full, "mask_full": mask_full}
            )
            fm = compute_classification_metrics(y_all[test_idx], probs_r)
            cal_r = compute_calibration_metrics(y_all[test_idx], probs_r)
            cal_c = compute_calibration_metrics(y_all[test_idx], probs_c)
            fold_rows_by_key[key].append(
                {
                    "fold": f,
                    "n_test": int(len(test_idx)),
                    "roc_auc": fm["roc_auc"],
                    "pr_auc": fm["pr_auc"],
                    "accuracy": fm["accuracy"],
                    "balanced_accuracy": fm["balanced_accuracy"],
                    "f1_score": fm["f1_score"],
                    "ece_raw": cal_r["ece"],
                    "ece_cal": cal_c["ece"],
                    "brier_raw": cal_r["brier_score"],
                    "brier_cal": cal_c["brier_score"],
                    "temperature": scaler.temperature,
                }
            )
            payload_f: Dict[str, Any] = {
                "model_state_dict": copy.deepcopy(model.state_dict()),
                "fusion_type": ftype,
                "modalities": list(TCGA_MODALITIES),
                "rna_representation": rep_tag,
                "ehr_in_features": int(ehr_t.shape[1]),
                "rna_in_features": int(rna_t.shape[1]),
                "fold": f,
                "temperature": scaler.temperature,
            }
            if use_pca16:
                payload_f["rna_pca_mean"] = pca_mu
                payload_f["rna_pca_components"] = pca_comp
            fold_payloads_by_key[key].append(payload_f)
            if fm["roc_auc"] > best_auc:
                best_auc = fm["roc_auc"]
                best_payload_by_key[key] = payload_f

    ablation_rows: List[Dict[str, Any]] = []
    for key, _, display_name in specs:
        fdf = pd.DataFrame(fold_rows_by_key[key])
        oof_m = compute_classification_metrics(y_all, oof_raw[key])
        cal_r = compute_calibration_metrics(y_all, oof_raw[key])
        cal_c = compute_calibration_metrics(y_all, oof_cal[key])
        ablation_rows.append(
            {
                "model_id": key,
                "display_name": display_name,
                "rna_representation": rep_tag,
                "rna_in_features": 16 if use_pca16 else 331,
                "cv_roc_auc_mean": round(float(fdf["roc_auc"].mean()), 4),
                "cv_roc_auc_sd": round(float(fdf["roc_auc"].std(ddof=1)), 4),
                "oof_roc_auc": round(float(oof_m["roc_auc"]), 4),
                "oof_pr_auc": round(float(oof_m["pr_auc"]), 4),
                "oof_accuracy": round(float(oof_m["accuracy"]), 4),
                "oof_f1": round(float(oof_m["f1_score"]), 4),
                "oof_ece_raw": round(float(cal_r["ece"]), 4),
                "oof_ece_temp_scaled": round(float(cal_c["ece"]), 4),
                "oof_brier_raw": round(float(cal_r["brier_score"]), 4),
                "oof_brier_temp_scaled": round(float(cal_c["brier_score"]), 4),
            }
        )
    return {
        "rep_tag": rep_tag,
        "use_pca16": use_pca16,
        "specs": specs,
        "ablation_rows": ablation_rows,
        "trained_folds": trained_folds,
        "oof_raw": oof_raw,
        "oof_cal": oof_cal,
        "oof_weights": oof_weights,
        "oof_mc_vars": oof_mc_vars,
        "fold_rows_by_key": fold_rows_by_key,
        "hist_by_key": hist_by_key,
        "best_payload_by_key": best_payload_by_key,
        "fold_payloads_by_key": fold_payloads_by_key,
        "params_by_key": params_by_key,
    }


def run_part_c_multimodal(
    out_root: Path,
    tcga_context: Dict[str, Any],
    seed: int = 42,
) -> Dict[str, Any]:
    """Run raw-331 vs fold-isolated PCA-16 comparison, select best config, and export final multimodal model."""
    mm_dir = ensure_dir(out_root / "multimodal")
    folds = tcga_context["folds"]
    y_all = tcga_context["y_all"]

    res_raw = _run_part_c_variant(tcga_context, use_pca16=False, seed=seed)
    res_pca = _run_part_c_variant(tcga_context, use_pca16=True, seed=seed)
    ablation_df = pd.DataFrame(res_raw["ablation_rows"] + res_pca["ablation_rows"])
    save_table(ablation_df, mm_dir, "rna_pca16_ablation", formats=("csv",))

    raw_prop = next(r for r in res_raw["ablation_rows"] if r["model_id"] == "proposed_final")
    pca_prop = next(r for r in res_pca["ablation_rows"] if r["model_id"] == "proposed_final")
    pca_improves_both = (pca_prop["oof_roc_auc"] > raw_prop["oof_roc_auc"]) and (
        pca_prop["oof_ece_raw"] < raw_prop["oof_ece_raw"]
        or pca_prop["oof_brier_raw"] < raw_prop["oof_brier_raw"]
    )
    active = res_pca if pca_improves_both else res_raw

    summary_rows: List[Dict[str, Any]] = []
    for key, _, display_name in active["specs"]:
        sub_dir = ensure_dir(mm_dir / ("proposed_folds" if key == "proposed_final" else key))
        for f, payload_f in enumerate(active["fold_payloads_by_key"][key]):
            torch.save(payload_f, sub_dir / f"fold_{f}_model.pt")
        save_ckpt_path = mm_dir / "final_proposed_model.pt" if key == "proposed_final" else sub_dir / "best_model.pt"
        torch.save(active["best_payload_by_key"][key], save_ckpt_path)

        fdf = pd.DataFrame(active["fold_rows_by_key"][key])
        save_table(fdf, sub_dir, "fold_metrics", formats=("csv",))
        oof_m = compute_classification_metrics(y_all, active["oof_raw"][key])
        oof_cal_r = compute_calibration_metrics(y_all, active["oof_raw"][key])
        oof_cal_c = compute_calibration_metrics(y_all, active["oof_cal"][key])
        param_count, weight_mb = active["params_by_key"][key]

        target_fig_dir = mm_dir if key == "proposed_final" else sub_dir
        _plot_history_df(pd.DataFrame(active["hist_by_key"][key]), target_fig_dir, display_name)
        _plot_confusion_and_roc(y_all, active["oof_raw"][key], target_fig_dir, display_name)

        summary_rows.append(
            {
                "track": "Part C (4-Modality Fusion 5-Fold CV)",
                "model_id": key,
                "display_name": display_name,
                "cohort": "TCGA-BRCA Paired (n=122, real k=2..4)",
                "n_eval": int(len(y_all)),
                "evaluation_protocol": "5-Fold Patient-Disjoint CV (T1 vs T2+)",
                "accuracy": round(oof_m["accuracy"], 4),
                "balanced_accuracy": round(oof_m["balanced_accuracy"], 4),
                "precision": round(oof_m["precision"], 4),
                "recall_sensitivity": round(oof_m["recall"], 4),
                "specificity": round(oof_m["specificity"], 4),
                "f1_score": round(oof_m["f1_score"], 4),
                "roc_auc": round(oof_m["roc_auc"], 4),
                "pr_auc": round(oof_m["pr_auc"], 4),
                "cv_roc_auc_mean_sd": f"{fdf['roc_auc'].mean():.4f} ± {fdf['roc_auc'].std(ddof=1):.4f}",
                "cv_f1_mean_sd": f"{fdf['f1_score'].mean():.4f} ± {fdf['f1_score'].std(ddof=1):.4f}",
                "brier_score": round(oof_cal_r["brier_score"], 4),
                "ece": round(oof_cal_r["ece"], 4),
                "ece_temp_scaled": round(oof_cal_c["ece"], 4),
                "brier_temp_scaled": round(oof_cal_c["brier_score"], 4),
                "total_parameters": int(param_count),
                "weight_memory_mb": float(weight_mb),
                "checkpoint_path": str(save_ckpt_path.relative_to(ROOT_DIR)),
            }
        )

    cv_preds_df = pd.DataFrame(
        {
            "patient_id": tcga_context["patient_ids"],
            "fold": folds,
            "y_true": y_all,
            "has_svs": tcga_context["has_svs"],
            "has_mri": tcga_context["has_mri"],
            "has_ehr": tcga_context["has_ehr"],
            "has_rna": tcga_context["has_rna"],
            "concat_prob": active["oof_raw"]["concat_baseline"],
            "late_fusion_prob": active["oof_raw"]["late_fusion"],
            "proposed_prob_raw": active["oof_raw"]["proposed_final"],
            "proposed_prob_calibrated": active["oof_cal"]["proposed_final"],
            "w_histopathology": active["oof_weights"]["proposed_final"][:, 0],
            "w_mri": active["oof_weights"]["proposed_final"][:, 1],
            "w_ehr": active["oof_weights"]["proposed_final"][:, 2],
            "w_rna_cnv": active["oof_weights"]["proposed_final"][:, 3],
            **active["oof_mc_vars"],
        }
    )
    cv_preds_df.to_parquet(mm_dir / "cv_predictions.parquet", index=False)
    save_table(pd.DataFrame(summary_rows), mm_dir, "multimodal_comparison", formats=("csv",))
    save_json(
        {
            "framework": "Missing-Modality-Resilient Adaptive Gated Attention Multimodal Network",
            "modalities": list(TCGA_MODALITIES),
            "rna_representation": active["rep_tag"],
            "rna_in_features": 16 if active["use_pca16"] else 331,
            "pca16_selected_over_raw": bool(pca_improves_both),
            "n_patients": len(y_all),
            "target": "pathologic_t_ge_2 (T1 vs T2+)",
            "modality_dropout_prob": 0.25,
            "checkpoint": "outputs/final_experiments/multimodal/final_proposed_model.pt",
        },
        mm_dir / "final_proposed_config.json",
    )
    return {
        "summary_rows": summary_rows,
        "trained_folds": active["trained_folds"],
        "oof_raw": active["oof_raw"],
        "oof_cal": active["oof_cal"],
        "oof_weights": active["oof_weights"],
        "oof_mc_vars": active["oof_mc_vars"],
        "cv_preds_df": cv_preds_df,
        "use_pca16": active["use_pca16"],
        "rna_in_features": 16 if active["use_pca16"] else 331,
    }


def run_part_d_evaluation(
    config: Dict[str, Any],
    manifest_df: pd.DataFrame,
    out_root: Path,
    tcga_context: Dict[str, Any],
    dual_oof: Dict[str, Dict[str, Any]],
    mm_res: Dict[str, Any],
    seed: int = 42,
) -> None:
    """Execute Exp 5-6 (ablations), Exp 7 (BUSI noise), Exp 8 (XAI + calibration + triage), Exp 9 (profiling), Obj 1 (stats)."""
    eval_dir = ensure_dir(out_root / "evaluation")
    xai_dir = ensure_dir(eval_dir / "xai")
    y_all = tcga_context["y_all"]
    trained_folds = mm_res["trained_folds"]

    # 1) Exp 5-6 Missing-Modality Ablations + Retention (%)
    ablation_scenarios: List[Tuple[str, Optional[List[int]]]] = [
        ("all_observed", None),
        ("drop_histopathology", [1, 2, 3]),
        ("drop_mri", [0, 2, 3]),
        ("drop_ehr", [0, 1, 3]),
        ("drop_rna_cnv", [0, 1, 2]),
        ("svs_plus_mri", [0, 1]),
        ("mri_plus_rna", [1, 3]),
        ("mri_only", [1]),
        ("svs_only", [0]),
        ("rna_only", [3]),
    ]
    ablation_rows: List[Dict[str, Any]] = []
    for key in ("concat_baseline", "late_fusion", "proposed_final"):
        base_auc = None
        base_f1 = None
        for sc_name, keep_cols in ablation_scenarios:
            sc_probs = np.full(len(y_all), np.nan, dtype=np.float64)
            for fd in trained_folds[key]:
                t_idx = fd["test_idx"]
                te_t = torch.from_numpy(t_idx)
                base_mask = fd["mask_full"][te_t].clone()
                if keep_cols is not None:
                    allowed = torch.zeros_like(base_mask)
                    for c in keep_cols:
                        allowed[:, c] = base_mask[:, c]
                    use_mask = allowed
                else:
                    use_mask = base_mask
                elig = use_mask.any(dim=1).numpy()
                if np.any(elig):
                    sub_inp = {k: v[te_t][elig] for k, v in fd["inputs_full"].items()}
                    with torch.no_grad():
                        out = fd["model"](sub_inp, use_mask[elig])
                        sc_probs[t_idx[elig]] = F.softmax(out["logits"], dim=-1)[:, 1].numpy()

            valid = ~np.isnan(sc_probs)
            m = compute_classification_metrics(y_all[valid], sc_probs[valid])
            if sc_name == "all_observed":
                base_auc = max(1e-6, m["roc_auc"])
                base_f1 = max(1e-6, m["f1_score"])
            ablation_rows.append(
                {
                    "model_id": key,
                    "scenario": sc_name,
                    "n_eligible": int(np.sum(valid)),
                    "roc_auc": round(m["roc_auc"], 4),
                    "f1_score": round(m["f1_score"], 4),
                    "accuracy": round(m["accuracy"], 4),
                    "auc_retention_pct": round(100.0 * m["roc_auc"] / float(base_auc), 2),
                    "f1_retention_pct": round(100.0 * m["f1_score"] / float(base_f1), 2),
                }
            )
    abl_df = pd.DataFrame(ablation_rows)
    save_table(abl_df, eval_dir, "missing_modality_ablations", formats=("csv",))

    fig_ab, ax_ab = plt.subplots(figsize=(10.0, 4.4))
    for key, lbl in (("concat_baseline", "Concat Baseline"), ("late_fusion", "Late Fusion"), ("proposed_final", "Proposed Masked+Drop")):
        sub = abl_df[abl_df["model_id"] == key]
        ax_ab.plot(sub["scenario"], sub["roc_auc"], marker="o", linewidth=1.8, label=lbl)
    ax_ab.set_title("Exp 5-6: Missing-Modality Drop & Fallback ROC-AUC (TCGA-122 OOF)")
    ax_ab.set_ylabel("ROC-AUC")
    ax_ab.tick_params(axis="x", rotation=28)
    ax_ab.grid(alpha=0.3)
    ax_ab.legend()
    fig_ab.tight_layout()
    save_figure(fig_ab, eval_dir, "missing_modality_retention", dpi=300, formats=("png",))

    # 2) Exp 7 Ultrasound Noise Robustness (using saved BUSI checkpoint from Part A)
    busi_ckpt = out_root / "unimodal" / "ultrasound" / "best_model.pt"
    us_model = UltrasoundClassifier(in_channels=1, d_embed=128)
    us_model.load_state_dict(_extract_sd(busi_ckpt), strict=True)
    us_model.eval()
    busi_test = manifest_df[
        (manifest_df["modality"].astype(str).str.lower() == "ultrasound")
        & (manifest_df["split"].astype(str).str.lower() == "test")
    ].sort_values("sample_id").reset_index(drop=True)
    us_imgs = torch.stack(
        [preprocess_modality_image(resolve_project_path(fp), modality="ultrasound", config=config, augment=False) for fp in busi_test["file_path"]],
        dim=0,
    )
    us_y = busi_test["label"].to_numpy(dtype=np.int64)
    noise_rows: List[Dict[str, Any]] = []
    for ntype, lvls in (("gaussian", [0.0, 0.05, 0.10, 0.20, 0.30]), ("salt_pepper", [0.0, 0.02, 0.05, 0.10]), ("speckle", [0.0, 0.10, 0.20, 0.35])):
        for lvl in lvls:
            noisy = apply_ultrasound_noise(us_imgs, noise_type=ntype, level=lvl, seed=seed)
            with torch.no_grad():
                probs = F.softmax(us_model(noisy)[0], dim=-1)[:, 1].numpy()
            m = compute_classification_metrics(us_y, probs)
            cal = compute_calibration_metrics(us_y, probs)
            noise_rows.append(
                {
                    "noise_type": ntype,
                    "severity": lvl,
                    "roc_auc": round(m["roc_auc"], 4),
                    "accuracy": round(m["accuracy"], 4),
                    "f1_score": round(m["f1_score"], 4),
                    "brier_score": round(cal["brier_score"], 4),
                }
            )
    noise_df = pd.DataFrame(noise_rows)
    save_table(noise_df, eval_dir, "busi_ultrasound_noise", formats=("csv",))

    fig_n, ax_n = plt.subplots(figsize=(6.4, 4.2))
    for ntype in ("gaussian", "salt_pepper", "speckle"):
        sub = noise_df[noise_df["noise_type"] == ntype]
        ax_n.plot(sub["severity"], sub["roc_auc"], marker="o", linewidth=1.8, label=ntype)
    ax_n.set_title("Exp 7: BUSI Ultrasound Noise Robustness (n=116)")
    ax_n.set_xlabel("Perturbation Severity")
    ax_n.set_ylabel("Test ROC-AUC")
    ax_n.grid(alpha=0.3)
    ax_n.legend()
    fig_n.tight_layout()
    save_figure(fig_n, eval_dir, "busi_ultrasound_noise", dpi=300, formats=("png",))

    # 3) Exp 8A Real Grad-CAM & Grad-CAM++ Overlays across 4 Imaging Modalities
    vision_specs: List[Tuple[str, nn.Module, str]] = [
        ("ultrasound", us_model, "ultrasound"),
        ("mammography", MammographyClassifier(in_channels=1, d_embed=128), "mammography"),
        ("mri", MRIClassifier(in_channels=1, d_embed=128), "mri"),
        ("histopathology_idc", HistopathologyClassifier(in_channels=3, d_embed=128), "histopathology"),
    ]
    for mod_dir_name, mod_net, manifest_mod in vision_specs:
        if mod_dir_name != "ultrasound":
            mod_net.load_state_dict(_extract_sd(out_root / "unimodal" / mod_dir_name / "best_model.pt"), strict=True)
        mod_net.eval()
        sub = manifest_df[
            (manifest_df["modality"].astype(str).str.lower() == manifest_mod)
            & (manifest_df["split"].astype(str).str.lower() == "test")
            & (manifest_df["label"] == 1)
        ].sort_values("sample_id")
        if sub.empty:
            continue
        sample_p = resolve_project_path(str(sub.iloc[0]["file_path"]))
        img_t = preprocess_modality_image(sample_p, modality=manifest_mod, config=config, augment=False).unsqueeze(0)
        target_layer = find_target_vision_layer(mod_net)
        gcam = GradCAM(mod_net, target_layer)
        gcam_pp = GradCAMPlusPlus(mod_net, target_layer)
        try:
            hm1 = gcam.generate(img_t, target_index=1)
            hm2 = gcam_pp.generate(img_t, target_index=1)
        finally:
            gcam.close()
            gcam_pp.close()

        disp = img_t[0].detach().cpu().numpy()
        disp_rgb = np.clip((np.transpose(disp, (1, 2, 0)) * 0.5 + 0.5) if disp.shape[0] == 3 else disp[0] * 0.5 + 0.5, 0.0, 1.0)
        fig_gc, axes_gc = plt.subplots(1, 3, figsize=(10.5, 3.4))
        cmap_base = None if disp.shape[0] == 3 else "gray"
        axes_gc[0].imshow(disp_rgb, cmap=cmap_base)
        axes_gc[0].set_title(f"{mod_dir_name} Input")
        axes_gc[1].imshow(disp_rgb, cmap=cmap_base)
        axes_gc[1].imshow(hm1, cmap="jet", alpha=0.42)
        axes_gc[1].set_title("Grad-CAM")
        axes_gc[2].imshow(disp_rgb, cmap=cmap_base)
        axes_gc[2].imshow(hm2, cmap="jet", alpha=0.42)
        axes_gc[2].set_title("Grad-CAM++")
        for a in axes_gc:
            a.axis("off")
        fig_gc.tight_layout()
        save_figure(fig_gc, xai_dir, f"gradcam_{mod_dir_name}", dpi=300, formats=("png",))

    # 4) Exp 8B Genuine Permutation SHAP on Clinical WBCD (30) + TCGA RNA_CNV-331 / EHR
    clin_df, clin_cols = load_clinical_wbcd_dataframe(resolve_project_path("datasets/Clinical/data.csv"))
    clin_df["patient_id"] = clin_df["id"].apply(lambda x: f"CLIN_{str(x).strip()}")
    clin_man = manifest_df[manifest_df["modality"] == "clinical"].merge(clin_df[["patient_id"] + clin_cols], on="patient_id", how="inner")
    clin_tr = clin_man[clin_man["split"] == "train"]
    clin_te = clin_man[clin_man["split"] == "test"].reset_index(drop=True)
    c_enc = TabularFeatureEncoder("wbcd", numeric_cols=clin_cols).fit(clin_tr[clin_cols])
    x_clin_tr = torch.from_numpy(c_enc.transform(clin_tr[clin_cols]))
    x_clin_te = torch.from_numpy(c_enc.transform(clin_te[clin_cols].iloc[:25]))
    clin_net = ClinicalDiagnosticMLP(in_features=30, d_embed=128)
    clin_net.load_state_dict(_extract_sd(out_root / "unimodal" / "clinical_wbcd" / "best_model.pt"), strict=True)
    clin_net.eval()
    clin_shap = compute_permutation_shap(
        lambda x: F.softmax(clin_net(x)[0], dim=-1)[:, 1], x_clin_te, x_clin_tr, n_permutations=24, seed=seed
    )
    clin_imp = pd.DataFrame(
        {"feature": clin_cols, "mean_abs_shap": np.mean(np.abs(clin_shap), axis=0), "mean_signed_shap": np.mean(clin_shap, axis=0)}
    ).sort_values("mean_abs_shap", ascending=False)
    save_table(clin_imp, xai_dir, "shap_clinical_wbcd", formats=("csv",))

    top12_c = clin_imp.head(12).iloc[::-1]
    fig_sc, ax_sc = plt.subplots(figsize=(7.2, 4.4))
    ax_sc.barh(top12_c["feature"], top12_c["mean_abs_shap"], color="#1f77b4")
    ax_sc.set_xlabel("Mean |Shapley Attribution|")
    ax_sc.set_title("Exp 8: Permutation SHAP — Clinical WBCD (Top 12)")
    fig_sc.tight_layout()
    save_figure(fig_sc, xai_dir, "shap_clinical_wbcd", dpi=300, formats=("png",))

    # TCGA Fold 0 Proposed Multimodal SHAP over RNA_CNV-331 & EHR
    f0 = trained_folds["proposed_final"][0]
    te0 = torch.from_numpy(f0["test_idx"])
    m0 = f0["model"]
    m0.eval()
    x_rna_te0 = f0["inputs_full"]["rna_cnv"][te0]
    svs_mean0 = f0["inputs_full"]["histopathology"][te0].mean(dim=0, keepdim=True)
    mri_mean0 = f0["inputs_full"]["mri"][te0].mean(dim=0, keepdim=True)
    ehr_mean0 = f0["inputs_full"]["ehr"][te0].mean(dim=0, keepdim=True)
    mk_rna0 = torch.tensor([[True, True, False, True]], dtype=torch.bool)
    rna_shap = compute_permutation_shap(
        lambda x_r: F.softmax(
            m0(
                {
                    "histopathology": svs_mean0.expand(len(x_r), -1),
                    "mri": mri_mean0.expand(len(x_r), -1),
                    "ehr": ehr_mean0.expand(len(x_r), -1),
                    "rna_cnv": x_r,
                },
                mk_rna0.expand(len(x_r), -1),
            )["logits"],
            dim=-1,
        )[:, 1],
        x_rna_te0[:10],
        f0["inputs_full"]["rna_cnv"],
        n_permutations=8,
        seed=seed,
    )
    rna_feat_names = (
        [f"RNA_CNV_PC{i + 1}" for i in range(mm_res["rna_in_features"])]
        if mm_res.get("use_pca16")
        else tcga_context["rna_cols"]
    )
    rna_imp = pd.DataFrame({"feature": rna_feat_names, "mean_abs_shap": np.mean(np.abs(rna_shap), axis=0)}).sort_values("mean_abs_shap", ascending=False)
    save_table(rna_imp.head(20), xai_dir, "shap_tcga_rna_cnv_top20", formats=("csv",))

    # TCGA Fold 0 SHAP over EHR features
    ehr_shap = compute_permutation_shap(
        lambda x_e: F.softmax(
            m0(
                {
                    "histopathology": svs_mean0.expand(len(x_e), -1),
                    "mri": mri_mean0.expand(len(x_e), -1),
                    "ehr": x_e,
                    "rna_cnv": f0["inputs_full"]["rna_cnv"][te0].mean(dim=0, keepdim=True).expand(len(x_e), -1),
                },
                torch.tensor([[True, True, True, True]], dtype=torch.bool).expand(len(x_e), -1),
            )["logits"],
            dim=-1,
        )[:, 1],
        f0["inputs_full"]["ehr"][te0][:10],
        f0["inputs_full"]["ehr"],
        n_permutations=16,
        seed=seed,
    )
    ehr_imp = pd.DataFrame(
        {"feature_idx": list(range(ehr_shap.shape[1])), "mean_abs_shap": np.mean(np.abs(ehr_shap), axis=0)}
    ).sort_values("mean_abs_shap", ascending=False)
    save_table(ehr_imp.head(15), xai_dir, "shap_tcga_ehr_top15", formats=("csv",))

    # 5) Exp 8C Modality Attention Weights (verifying w_k == 0 strictly when absent)
    cv_df = mm_res["cv_preds_df"]
    weight_summary_rows = []
    for mod, h_col, w_col in (
        ("histopathology", "has_svs", "w_histopathology"),
        ("mri", "has_mri", "w_mri"),
        ("ehr", "has_ehr", "w_ehr"),
        ("rna_cnv", "has_rna", "w_rna_cnv"),
    ):
        pres = cv_df[cv_df[h_col]][w_col]
        abse = cv_df[~cv_df[h_col]][w_col]
        weight_summary_rows.append(
            {
                "modality": mod,
                "n_present": int(len(pres)),
                "mean_weight_when_present": round(float(pres.mean()), 4),
                "n_absent": int(len(abse)),
                "max_weight_when_absent": round(float(abse.max()) if len(abse) > 0 else 0.0, 8),
            }
        )
    w_df = pd.DataFrame(weight_summary_rows)
    save_table(w_df, xai_dir, "modality_attention_weights", formats=("csv",))

    fig_w, ax_w = plt.subplots(figsize=(6.0, 3.8))
    ax_w.bar(w_df["modality"], w_df["mean_weight_when_present"], color=["#2ca02c", "#1f77b4", "#ff7f0e", "#9467bd"])
    ax_w.set_ylabel("Mean Attention Gate Weight (Present)")
    ax_w.set_title("Exp 8: Adaptive Modality Gate Weights (w_k = 0 when missing)")
    ax_w.grid(axis="y", alpha=0.3)
    fig_w.tight_layout()
    save_figure(fig_w, xai_dir, "modality_attention_weights", dpi=300, formats=("png",))

    # 5B) Objective 3 Quantitative XAI Faithfulness (masking w_max vs w_min active modality across OOF)
    faith_rows_all: List[Dict[str, Any]] = []
    for fd in trained_folds["proposed_final"]:
        t_idx = fd["test_idx"]
        te_t = torch.from_numpy(t_idx)
        base_m = fd["mask_full"][te_t]
        sub_inp = {k: v[te_t] for k, v in fd["inputs_full"].items()}

        def _pred_fn(msk: torch.Tensor, mdl: nn.Module = fd["model"], inp: Dict[str, torch.Tensor] = sub_inp) -> Tuple[np.ndarray, np.ndarray]:
            with torch.no_grad():
                out = mdl(inp, msk)
                p = F.softmax(out["logits"], dim=-1)[:, 1].numpy()
                w = out["confidence_weights"].numpy()
                return p, w

        f_res = evaluate_modality_faithfulness(_pred_fn, base_m, TCGA_MODALITIES)
        for r in f_res["rows"]:
            r_copy = dict(r)
            r_copy["patient_id"] = tcga_context["patient_ids"][int(t_idx[r["sample_index"]])]
            r_copy["fold"] = int(fd["fold"])
            faith_rows_all.append(r_copy)

    faith_df = pd.DataFrame(faith_rows_all)
    n_el_f = max(1, len(faith_df))
    faith_summary = pd.DataFrame(
        [
            {
                "perturbation": "mask_highest_weighted_modality (w_max)",
                "n_eligible": int(len(faith_df)),
                "mean_abs_delta_p": round(float(faith_df["abs_delta_p_drop_max"].mean()), 6),
                "std_abs_delta_p": round(float(faith_df["abs_delta_p_drop_max"].std(ddof=1)), 6),
                "median_abs_delta_p": round(float(faith_df["abs_delta_p_drop_max"].median()), 6),
                "decision_flip_rate_pct": round(100.0 * float(faith_df["pred_flip_drop_max"].sum()) / n_el_f, 2),
            },
            {
                "perturbation": "mask_lowest_weighted_modality (w_min)",
                "n_eligible": int(len(faith_df)),
                "mean_abs_delta_p": round(float(faith_df["abs_delta_p_drop_min"].mean()), 6),
                "std_abs_delta_p": round(float(faith_df["abs_delta_p_drop_min"].std(ddof=1)), 6),
                "median_abs_delta_p": round(float(faith_df["abs_delta_p_drop_min"].median()), 6),
                "decision_flip_rate_pct": round(100.0 * float(faith_df["pred_flip_drop_min"].sum()) / n_el_f, 2),
            },
        ]
    )
    save_table(faith_summary, xai_dir, "faithfulness_ablation", formats=("csv",))
    save_table(faith_df, xai_dir, "faithfulness_ablation_per_patient", formats=("csv",))

    # 6) Exp 8D Calibration, MC Dropout & 3-Tier Clinical Triage
    p_raw = mm_res["oof_raw"]["proposed_final"]
    p_cal = mm_res["oof_cal"]["proposed_final"]
    cal_raw = compute_calibration_metrics(y_all, p_raw)
    cal_ts = compute_calibration_metrics(y_all, p_cal)
    confs_r, accs_r, _ = reliability_curve_bins(y_all, p_raw, n_bins=8)
    confs_c, accs_c, _ = reliability_curve_bins(y_all, p_cal, n_bins=8)
    fig_rel, ax_rel = plt.subplots(figsize=(5.2, 4.6))
    ax_rel.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")
    ax_rel.plot(confs_r, accs_r, marker="o", label=f"Uncalibrated (ECE={cal_raw['ece']:.3f})")
    ax_rel.plot(confs_c, accs_c, marker="s", label=f"Temp Scaled (ECE={cal_ts['ece']:.3f})")
    ax_rel.set_xlabel("Predicted Probability")
    ax_rel.set_ylabel("Empirical Positive Fraction")
    ax_rel.set_title("Exp 8: Reliability Diagram (Proposed Final OOF n=122)")
    ax_rel.legend()
    ax_rel.grid(alpha=0.3)
    fig_rel.tight_layout()
    save_figure(fig_rel, eval_dir, "reliability_diagram", dpi=300, formats=("png",))

    mc_mean = mm_res["oof_mc_vars"]["mc_mean_prob"]
    mc_std = mm_res["oof_mc_vars"]["mc_std"]
    max_conf = np.maximum(mc_mean, 1.0 - mc_mean)
    tier = np.where((max_conf >= 0.70) & (mc_std <= 0.06), "Tier1_AutoReport", np.where((max_conf < 0.60) | (mc_std > 0.10), "Tier3_EscalateUncertain", "Tier2_StandardReview"))
    triage_rows = []
    for t_name in ("Tier1_AutoReport", "Tier2_StandardReview", "Tier3_EscalateUncertain"):
        idx_t = tier == t_name
        cnt = int(np.sum(idx_t))
        acc_t = float(np.mean((p_cal[idx_t] >= 0.5).astype(int) == y_all[idx_t])) if cnt > 0 else 0.0
        triage_rows.append(
            {
                "triage_tier": t_name,
                "patient_count": cnt,
                "pct_of_cohort": round(100.0 * cnt / len(y_all), 2),
                "calibrated_accuracy": round(acc_t, 4),
                "mean_mc_std": round(float(np.mean(mc_std[idx_t])) if cnt > 0 else 0.0, 4),
            }
        )
    save_table(pd.DataFrame(triage_rows), eval_dir, "clinical_triage_summary", formats=("csv",))
    save_table(
        pd.DataFrame(
            [
                {"state": "Uncalibrated", **cal_raw, "mean_mc_std": round(float(mc_std.mean()), 4), "mean_mutual_info": round(float(mm_res["oof_mc_vars"]["mutual_information"].mean()), 5)},
                {"state": "TemperatureScaled", **cal_ts, "mean_mc_std": round(float(mc_std.mean()), 4), "mean_mutual_info": round(float(mm_res["oof_mc_vars"]["mutual_information"].mean()), 5)},
            ]
        ),
        eval_dir,
        "calibration_uncertainty_summary",
        formats=("csv",),
    )

    # 7) Exp 9 Efficiency Profiling (Unimodal, Dual-Modal, Concat/Late, Final Multimodal)
    gpu_status = "CUDA Active" if torch.cuda.is_available() else "N/A (CPU-only host)"
    prof_rows: List[Dict[str, Any]] = []

    class _FusionInputWrap(nn.Module):
        def __init__(self, inner: nn.Module, modalities: Tuple[str, ...]) -> None:
            super().__init__()
            self.inner = inner
            self.modalities = modalities
        def forward(self, svs: torch.Tensor, mri: torch.Tensor, ehr: torch.Tensor, rna: torch.Tensor, msk: torch.Tensor) -> Any:
            return self.inner({"histopathology": svs, "mri": mri, "ehr": ehr, "rna_cnv": rna}, msk)

    ehr_d = int(trained_folds["proposed_final"][0]["inputs_full"]["ehr"].shape[1])
    rna_d_mm = int(mm_res["rna_in_features"])
    dummy_dual = (torch.randn(1, 128), torch.randn(1, 128), torch.randn(1, ehr_d), torch.randn(1, 331))
    dummy_mm = (torch.randn(1, 128), torch.randn(1, 128), torch.randn(1, ehr_d), torch.randn(1, rna_d_mm))
    targets_prof: List[Tuple[str, str, nn.Module, Tuple[Any, ...]]] = [
        ("Unimodal", "Mammography (CBIS-DDSM)", MammographyClassifier(in_channels=1, d_embed=128), (torch.randn(1, 1, 224, 224),)),
        ("Unimodal", "Ultrasound (BUSI)", UltrasoundClassifier(in_channels=1, d_embed=128), (torch.randn(1, 1, 224, 224),)),
        ("Unimodal", "Histopathology (IDC/SVS)", HistopathologyClassifier(in_channels=3, d_embed=128), (torch.randn(1, 3, 224, 224),)),
        ("Unimodal", "MRI (TCGA)", MRIClassifier(in_channels=1, d_embed=128), (torch.randn(1, 1, 224, 224),)),
        ("Unimodal", "Clinical (WBCD)", ClinicalDiagnosticMLP(in_features=30, d_embed=128), (torch.randn(1, 30),)),
        ("Unimodal", "EHR (BRCA-33)", EHRExpertMLP(in_features=33, d_embed=128), (torch.randn(1, 33),)),
        ("Unimodal", "Genomic (GSE45827-54675)", GenomicExpertNetwork(in_features=54675, latent_dim=128), (torch.randn(1, 54675),)),
        ("Unimodal", "Genomic (TCGA RNA_CNV-331)", GenomicMicroarrayEncoder(in_features=331, d_embed=128), (torch.randn(1, 331),)),
        (
            "Dual-Modal",
            "Dual MRI+RNA_CNV (Fusion Core+TabEnc)",
            _FusionInputWrap(TCGAPairOrMultiWrapper(("mri", "rna_cnv"), "proposed_masked", ehr_d, 331), ("mri", "rna_cnv")),
            (*dummy_dual, torch.ones(1, 2, dtype=torch.bool)),
        ),
        (
            "Multimodal",
            "Exp 2: ConcatFusionNet (TCGA-4)",
            _FusionInputWrap(trained_folds["concat_baseline"][0]["model"], TCGA_MODALITIES),
            (*dummy_mm, torch.ones(1, 4, dtype=torch.bool)),
        ),
        (
            "Multimodal",
            "Exp 3: LateFusionEnsemble (TCGA-4)",
            _FusionInputWrap(trained_folds["late_fusion"][0]["model"], TCGA_MODALITIES),
            (*dummy_mm, torch.ones(1, 4, dtype=torch.bool)),
        ),
        (
            "Multimodal",
            f"Exp 4: Final Proposed Multimodal (TCGA-4, rna={rna_d_mm})",
            _FusionInputWrap(trained_folds["proposed_final"][0]["model"], TCGA_MODALITIES),
            (*dummy_mm, torch.ones(1, 4, dtype=torch.bool)),
        ),
    ]
    for family, name, mod, d_args in targets_prof:
        mod.eval()
        pi = ModelProfiler.count_parameters(mod)
        fi = ModelProfiler.profile_macs_flops(mod, *d_args)
        li = ModelProfiler.benchmark_latency(lambda m=mod, x=d_args: m(*x), warmup_runs=3, measure_runs=15)
        prof_rows.append(
            {
                "family": family,
                "component": name,
                "params_m": round(pi["total_parameters"] / 1e6, 4),
                "weight_mb": pi["weight_memory_mb"],
                "mflops": fi["mflops"],
                "gflops": fi["gflops"],
                "cpu_mean_ms": li["mean_ms"],
                "cpu_p95_ms": li["p95_ms"],
                "gpu_latency_ms": gpu_status,
            }
        )
    save_table(pd.DataFrame(prof_rows), eval_dir, "efficiency_profiling", formats=("csv",))

    # 8) Obj 1 Statistical Validation (Proposed Multimodal vs Concat, Late, Dual-Modal & Unimodal TCGA on paired patients)
    stat_rows: List[Dict[str, Any]] = []
    p_prop = mm_res["oof_raw"]["proposed_final"]
    # Bootstrap CI for Proposed Final
    _, auc_lo, auc_hi = compute_bootstrap_confidence_interval(
        y_all, p_prop, lambda yt, yp: compute_classification_metrics(yt, yp)["roc_auc"], n_resamples=1000, seed=seed
    )
    _, f1_lo, f1_hi = compute_bootstrap_confidence_interval(
        y_all, p_prop, lambda yt, yp: compute_classification_metrics(yt, yp)["f1_score"], n_resamples=1000, seed=seed
    )
    for comp_key, comp_probs in (
        ("exp2_concat_baseline", mm_res["oof_raw"]["concat_baseline"]),
        ("exp3_late_fusion", mm_res["oof_raw"]["late_fusion"]),
    ):
        dl = delong_roc_test(y_all, p_prop, comp_probs)
        mc = mcnemar_test(y_all, (p_prop >= 0.5).astype(int), (comp_probs >= 0.5).astype(int))
        stat_rows.append(
            {
                "comparison": f"Proposed Final vs {comp_key}",
                "n_paired": len(y_all),
                "auc_proposed": round(dl["auc_a"], 4),
                "proposed_95ci": f"[{auc_lo:.4f}, {auc_hi:.4f}]",
                "auc_comparator": round(dl["auc_b"], 4),
                "delta_auc": round(dl["delta_auc"], 4),
                "delong_p": round(dl["p_value"], 6),
                "mcnemar_p": round(mc["p_value"], 6),
                "proposed_f1_95ci": f"[{f1_lo:.4f}, {f1_hi:.4f}]",
            }
        )
    for pair_id, info in dual_oof.items():
        idx = info["elig_indices"]
        dl = delong_roc_test(y_all[idx], p_prop[idx], info["probs"])
        mc = mcnemar_test(y_all[idx], (p_prop[idx] >= 0.5).astype(int), (info["probs"] >= 0.5).astype(int))
        stat_rows.append(
            {
                "comparison": f"Proposed Final vs Dual {pair_id}",
                "n_paired": int(len(idx)),
                "auc_proposed": round(dl["auc_a"], 4),
                "proposed_95ci": f"[{auc_lo:.4f}, {auc_hi:.4f}]",
                "auc_comparator": round(dl["auc_b"], 4),
                "delta_auc": round(dl["delta_auc"], 4),
                "delong_p": round(dl["p_value"], 6),
                "mcnemar_p": round(mc["p_value"], 6),
                "proposed_f1_95ci": f"[{f1_lo:.4f}, {f1_hi:.4f}]",
            }
        )
    for uni_tcga in ("tcga_mri", "tcga_svs", "tcga_rna_cnv_331", "tcga_ehr_33"):
        up_df = pd.read_parquet(out_root / "unimodal" / uni_tcga / "oof_predictions.parquet")
        pid_to_idx = {pid: i for i, pid in enumerate(tcga_context["patient_ids"])}
        idx = np.asarray([pid_to_idx[str(p)] for p in up_df["patient_id"]], dtype=int)
        dl = delong_roc_test(y_all[idx], p_prop[idx], up_df["prob_pos"].to_numpy())
        mc = mcnemar_test(y_all[idx], (p_prop[idx] >= 0.5).astype(int), (up_df["prob_pos"].to_numpy() >= 0.5).astype(int))
        stat_rows.append(
            {
                "comparison": f"Proposed Final vs Unimodal {uni_tcga}",
                "n_paired": int(len(idx)),
                "auc_proposed": round(dl["auc_a"], 4),
                "proposed_95ci": f"[{auc_lo:.4f}, {auc_hi:.4f}]",
                "auc_comparator": round(dl["auc_b"], 4),
                "delta_auc": round(dl["delta_auc"], 4),
                "delong_p": round(dl["p_value"], 6),
                "mcnemar_p": round(mc["p_value"], 6),
                "proposed_f1_95ci": f"[{f1_lo:.4f}, {f1_hi:.4f}]",
            }
        )
    save_table(pd.DataFrame(stat_rows), eval_dir, "statistical_validation", formats=("csv",))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Execute complete Parts A-D experimental pipeline.")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    setup_logging_from_config(config)
    seed = int(config.get("project", {}).get("random_seed", 42))
    set_deterministic_seed(seed=seed, deterministic_algorithms=True)
    _ = get_device("cpu")

    out_root = ensure_dir(resolve_project_path("outputs/final_experiments"))
    manifest_df = pd.read_parquet(resolve_project_path("outputs/tables/curated_master_manifest.parquet"))

    splits_df = pd.read_parquet(resolve_project_path("outputs/splits/tcga_paired_multimodal_splits.parquet")).sort_values("patient_id").reset_index(drop=True)
    patient_ids = [str(p) for p in splits_df["patient_id"].tolist()]
    folds = splits_df["fold"].to_numpy(dtype=int)
    t_map = _load_tcga_mri_t_stage_labels(ROOT_DIR)
    y_all = np.asarray([t_map[p] for p in patient_ids], dtype=np.int64)

    ckpt_dir = resolve_project_path("outputs/checkpoints/phase3")
    vis = _load_or_extract_tcga_vision(
        patient_ids, manifest_df, config, ckpt_dir, resolve_project_path("outputs/cache/tcga_vision_tokens_cap16.npz"), seed=seed
    )

    rna_raw_df = pd.read_csv(resolve_project_path("datasets/Vision_Genomic_Fusion/RNA_CNV_ModelReady.csv"))
    rna_raw_df["Patient_ID"] = rna_raw_df["Patient_ID"].astype(str).str.strip()
    rna_cols = [c for c in rna_raw_df.columns if c != "Patient_ID"]
    rna_aligned = pd.DataFrame({"Patient_ID": patient_ids}).merge(rna_raw_df, on="Patient_ID", how="left")

    ehr_raw = load_ehr_brca_dataframe(resolve_project_path("datasets/EHR/BRCA.csv"), drop_missing_targets=False, deduplicate=True)
    ehr_raw["Patient_ID"] = ehr_raw["Patient_ID"].astype(str).str.strip()
    ehr_num_cols = ["Age", "Protein1", "Protein2", "Protein3", "Protein4"]
    ehr_cat_cols = ["Gender", "Tumour_Stage", "Histology", "ER status", "PR status", "HER2 status", "Surgery_type"]
    ehr_cols = [c for c in ehr_num_cols + ehr_cat_cols if c in ehr_raw.columns]
    ehr_aligned = pd.DataFrame({"Patient_ID": patient_ids}).merge(
        ehr_raw[["Patient_ID"] + ehr_cols].drop_duplicates(subset=["Patient_ID"]), on="Patient_ID", how="left"
    )
    has_ehr = ehr_aligned["Age"].notna().to_numpy(dtype=bool)
    has_rna = rna_aligned[rna_cols[0]].notna().to_numpy(dtype=bool)
    mask_np = np.stack([vis["has_histopathology"], vis["has_mri"], has_ehr, has_rna], axis=1).astype(bool)

    tcga_context: Dict[str, Any] = {
        "patient_ids": patient_ids,
        "folds": folds,
        "y_all": y_all,
        "labels_t": torch.from_numpy(y_all),
        "svs_t": torch.from_numpy(vis["histopathology"]),
        "mri_t": torch.from_numpy(vis["mri"]),
        "has_svs": vis["has_histopathology"],
        "has_mri": vis["has_mri"],
        "has_ehr": has_ehr,
        "has_rna": has_rna,
        "mask_np": mask_np,
        "rna_aligned": rna_aligned,
        "rna_cols": rna_cols,
        "ehr_aligned": ehr_aligned,
        "ehr_num_cols": ehr_num_cols,
        "ehr_cat_cols": ehr_cat_cols,
        "ehr_cols": ehr_cols,
    }

    uni_rows = run_part_a_unimodal(config, out_root, tcga_context, seed=seed)
    dual_rows, dual_oof = run_part_b_dual_modal(out_root, tcga_context, seed=seed)
    mm_res = run_part_c_multimodal(out_root, tcga_context, seed=seed)
    run_part_d_evaluation(config, manifest_df, out_root, tcga_context, dual_oof, mm_res, seed=seed)

    master_df = pd.DataFrame(uni_rows + dual_rows + mm_res["summary_rows"])
    save_table(master_df, out_root, "master_results_table", formats=("csv", "md"))
    print("COMPLETE FINAL PIPELINE (PARTS A-D) FINISHED SUCCESSFULLY")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
