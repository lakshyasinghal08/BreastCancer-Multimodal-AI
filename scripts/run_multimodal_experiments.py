"""Run genuine Track A (TCGA-122 5-fold CV Exp 2-6), Track B (BUSI noise Exp 7), and Exp 9 Profiling."""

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
from src.datasets.modality_loaders import _load_tcga_mri_t_stage_labels
from src.evaluation import (
    ModelProfiler,
    apply_ultrasound_noise,
    compute_bootstrap_confidence_interval,
    compute_classification_metrics,
    delong_roc_test,
    mcnemar_test,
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
from src.preprocessing.tabular import TabularFeatureEncoder, load_ehr_brca_dataframe
from src.utils.config import load_config
from src.utils.export import save_figure, save_json, save_table
from src.utils.logging import setup_logging_from_config
from src.utils.paths import ensure_dir, resolve_project_path
from src.utils.reproducibility import get_device, set_deterministic_seed

TCGA_MODALITIES: Tuple[str, ...] = ("histopathology", "mri", "ehr", "rna_cnv")
VISION_SAMPLE_CAP: int = 16


def _extract_state_dict(ckpt_path: Path) -> Dict[str, torch.Tensor]:
    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        return payload["model_state_dict"]
    if isinstance(payload, dict) and "state_dict" in payload:
        return payload["state_dict"]
    return payload


def _extract_tcga_vision_tokens(
    patient_ids: List[str],
    manifest_df: pd.DataFrame,
    config: Dict[str, Any],
    ckpt_dir: Path,
    cache_path: Path,
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Deterministically extract patient-level 128-D embeddings from frozen MRI & SVS experts."""
    if cache_path.exists():
        loaded = np.load(cache_path, allow_pickle=False)
        if list(loaded["patient_ids"]) == patient_ids:
            return {
                "histopathology": loaded["histopathology"].astype(np.float32),
                "mri": loaded["mri"].astype(np.float32),
                "has_histopathology": loaded["has_histopathology"].astype(bool),
                "has_mri": loaded["has_mri"].astype(bool),
            }

    histo_model = HistopathologyClassifier(in_channels=3, d_embed=128)
    histo_model.load_state_dict(_extract_state_dict(ckpt_dir / "histopathology" / "best_model.pt"), strict=True)
    histo_model.eval()

    mri_model = MRIClassifier(in_channels=1, d_embed=128)
    mri_model.load_state_dict(_extract_state_dict(ckpt_dir / "mri" / "best_model.pt"), strict=True)
    mri_model.eval()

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
        for mod, model, out_arr, mask_arr in (
            ("histopathology", histo_model, svs_emb, has_svs),
            ("mri", mri_model, mri_emb, has_mri),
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
                abs_p = resolve_project_path(rel_fp)
                if not abs_p.exists():
                    continue
                try:
                    tensors.append(preprocess_modality_image(abs_p, modality=mod, config=config, augment=False))
                except Exception:
                    continue
            if tensors:
                batch = torch.stack(tensors, dim=0)
                with torch.no_grad():
                    z = model.extract_features(batch)
                out_arr[row_i] = z.mean(dim=0).cpu().numpy().astype(np.float32)
                mask_arr[row_i] = True

    ensure_dir(cache_path.parent)
    np.savez_compressed(
        cache_path,
        patient_ids=np.asarray(patient_ids),
        histopathology=svs_emb,
        mri=mri_emb,
        has_histopathology=has_svs,
        has_mri=has_mri,
    )
    return {
        "histopathology": svs_emb,
        "mri": mri_emb,
        "has_histopathology": has_svs,
        "has_mri": has_mri,
    }


class TCGAPairedExperimentWrapper(nn.Module):
    """Couples frozen imaging embeddings + fold-trained EHR/RNA encoders with a fusion head."""

    def __init__(
        self,
        fusion_type: str,
        ehr_in_features: int,
        rna_in_features: int = 331,
        d_embed: int = 128,
        dropout: float = 0.25,
        modality_dropout_prob: float = 0.25,
    ) -> None:
        super().__init__()
        self.fusion_type = fusion_type
        self.d_embed = d_embed
        self.modality_dropout_prob = float(modality_dropout_prob) if fusion_type == "proposed_masked" else 0.0

        self.ehr_encoder = TCGAEHREncoder(in_features=ehr_in_features, d_embed=d_embed, dropout=0.15)
        self.rna_encoder = GenomicMicroarrayEncoder(in_features=rna_in_features, d_embed=d_embed, dropout=0.2)

        if fusion_type == "concat":
            self.fusion_head: nn.Module = ConcatFusionNet(
                num_modalities=4, d_embed=d_embed, hidden_dim=128, num_classes=2, dropout=dropout
            )
        elif fusion_type == "late_fusion":
            self.fusion_head = LateFusionEnsemble(
                num_modalities=4, d_embed=d_embed, num_classes=2, dropout=dropout
            )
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
                num_modalities=4,
                modality_dropout_prob=modality_dropout_prob,
            )
        else:
            raise ValueError(f"Unknown fusion_type: {fusion_type!r}")

    def forward(
        self,
        svs_emb: torch.Tensor,
        mri_emb: torch.Tensor,
        ehr_x: torch.Tensor,
        rna_x: torch.Tensor,
        modality_mask: torch.Tensor,
    ) -> Dict[str, Any]:
        ehr_tok = self.ehr_encoder(ehr_x)
        rna_tok = self.rna_encoder(rna_x)
        tokens = torch.stack([svs_emb, mri_emb, ehr_tok, rna_tok], dim=1)
        if self.fusion_type == "proposed_masked":
            return self.fusion_head.forward_from_latent(tokens, modality_mask)

        # ConcatFusionNet and LateFusionEnsemble do not apply Modality Dropout during training
        zeroed = tokens * modality_mask.float().unsqueeze(-1)
        return self.fusion_head.forward_from_latent(zeroed, modality_mask)


def _train_single_fold(
    fusion_type: str,
    fold_idx: int,
    svs_emb: torch.Tensor,
    mri_emb: torch.Tensor,
    ehr_x: torch.Tensor,
    rna_x: torch.Tensor,
    mask: torch.Tensor,
    labels: torch.Tensor,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    seed: int = 42,
    max_epochs: int = 60,
) -> Tuple[TCGAPairedExperimentWrapper, TemperatureScaler, Dict[str, Any]]:
    set_deterministic_seed(seed=seed + fold_idx * 17, deterministic_algorithms=True)
    model = TCGAPairedExperimentWrapper(
        fusion_type=fusion_type,
        ehr_in_features=int(ehr_x.shape[1]),
        rna_in_features=int(rna_x.shape[1]),
        d_embed=128,
        dropout=0.25,
        modality_dropout_prob=0.25,
    )

    tr_labels = labels[train_idx].numpy()
    n_pos = max(1, int(np.sum(tr_labels == 1)))
    n_neg = max(1, int(np.sum(tr_labels == 0)))
    tot = float(n_pos + n_neg)
    class_w = torch.tensor([tot / (2.0 * n_neg), tot / (2.0 * n_pos)], dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=class_w)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-5)

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    patience_ctr = 0
    patience = 15

    tr_t = torch.from_numpy(train_idx)
    va_t = torch.from_numpy(val_idx)

    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = tr_t[torch.randperm(len(tr_t))]
        for start in range(0, len(perm), 24):
            b = perm[start : start + 24]
            optimizer.zero_grad(set_to_none=True)
            out = model(svs_emb[b], mri_emb[b], ehr_x[b], rna_x[b], mask[b])
            loss = criterion(out["logits"], labels[b])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_out = model(svs_emb[va_t], mri_emb[va_t], ehr_x[va_t], rna_x[va_t], mask[va_t])
            va_loss = float(criterion(va_out["logits"], labels[va_t]).item())

        if epoch >= 8:
            if va_loss < best_val_loss - 1e-4:
                best_val_loss = va_loss
                best_state = copy.deepcopy(model.state_dict())
                patience_ctr = 0
            else:
                patience_ctr += 1
                if patience_ctr >= patience:
                    break

    model.load_state_dict(best_state)
    model.eval()
    scaler = TemperatureScaler()
    with torch.no_grad():
        va_logits = model(svs_emb[va_t], mri_emb[va_t], ehr_x[va_t], rna_x[va_t], mask[va_t])["logits"]
        scaler.fit(va_logits.numpy(), labels[va_t].numpy())
    return model, scaler, {"best_val_loss": best_val_loss, "temperature": scaler.temperature}


def _predict_masked(
    model: TCGAPairedExperimentWrapper,
    scaler: TemperatureScaler,
    svs_emb: torch.Tensor,
    mri_emb: torch.Tensor,
    ehr_x: torch.Tensor,
    rna_x: torch.Tensor,
    eval_mask: torch.Tensor,
) -> Dict[str, np.ndarray]:
    model.eval()
    with torch.no_grad():
        out = model(svs_emb, mri_emb, ehr_x, rna_x, eval_mask)
        logits = out["logits"].numpy()
        probs_raw = F.softmax(out["logits"], dim=-1)[:, 1].numpy()
        probs_cal = scaler.predict_proba(logits)
    return {
        "probs_raw": probs_raw,
        "probs_cal": probs_cal,
        "logits": logits,
        "conf_weights": out.get("confidence_weights", torch.zeros((len(logits), 4))).numpy(),
    }


def run_track_a_cv(
    config: Dict[str, Any],
    manifest_df: pd.DataFrame,
    out_dir: Path,
    fig_dir: Path,
    seed: int = 42,
) -> Dict[str, Any]:
    """Execute Exp 2-6 across all 122 paired TCGA-BRCA patients using 5-fold patient-disjoint CV."""
    splits_path = resolve_project_path("outputs/splits/tcga_paired_multimodal_splits.parquet")
    tcga_splits = pd.read_parquet(splits_path).sort_values("patient_id").reset_index(drop=True)
    patient_ids = [str(p) for p in tcga_splits["patient_id"].tolist()]
    folds = tcga_splits["fold"].to_numpy(dtype=int)

    t_map = _load_tcga_mri_t_stage_labels(ROOT_DIR)
    y_all = np.asarray([t_map[p] for p in patient_ids], dtype=np.int64)

    # Extract frozen MRI & Histopathology SVS 128-D tokens cleanly once per patient
    ckpt_dir = resolve_project_path(config.get("paths", {}).get("checkpoints_dir", "outputs/checkpoints")) / "phase3"
    cache_path = resolve_project_path("outputs/cache/tcga_vision_tokens_cap16.npz")
    vis = _extract_tcga_vision_tokens(patient_ids, manifest_df, config, ckpt_dir, cache_path, seed=seed)

    # Load raw RNA_CNV-331 and EHR-33 BRCA.csv mapped strictly by Patient_ID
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
        ehr_raw[["Patient_ID"] + ehr_cols].drop_duplicates(subset=["Patient_ID"]),
        on="Patient_ID",
        how="left",
    )
    has_ehr = ehr_aligned["Age"].notna().to_numpy(dtype=bool)
    has_rna = rna_aligned[rna_cols[0]].notna().to_numpy(dtype=bool)

    mask_np = np.stack(
        [vis["has_histopathology"], vis["has_mri"], has_ehr, has_rna],
        axis=1,
    ).astype(bool)
    svs_t = torch.from_numpy(vis["histopathology"])
    mri_t = torch.from_numpy(vis["mri"])
    labels_t = torch.from_numpy(y_all)

    models_spec = [
        ("exp2_concat_baseline", "concat", "Exp 2: ConcatFusionNet (Zero-Pad, No Dropout)"),
        ("exp3_late_fusion", "late_fusion", "Exp 3: LateFusionEnsemble (Masked Prob Avg)"),
        ("exp4_proposed_masked", "proposed_masked", "Exp 4: Masked Gated Attention + Modality Dropout"),
    ]

    oof_store: Dict[str, Dict[str, np.ndarray]] = {
        key: {
            "probs_raw": np.zeros(len(patient_ids), dtype=np.float64),
            "probs_cal": np.zeros(len(patient_ids), dtype=np.float64),
            "conf_weights": np.zeros((len(patient_ids), 4), dtype=np.float64),
        }
        for key, _, _ in models_spec
    }
    fold_rows: List[Dict[str, Any]] = []

    # Exp 5 (Single-modality drops) and Exp 6 (Subset fallbacks) OOF prediction stores
    drop_scenarios = [
        ("all_observed", None),
        ("drop_histopathology", 0),
        ("drop_mri", 1),
        ("drop_ehr", 2),
        ("drop_rna_cnv", 3),
    ]
    subset_scenarios = [
        ("all_observed", [0, 1, 2, 3]),
        ("mri_only", [1]),
        ("rna_only", [3]),
        ("svs_only", [0]),
        ("mri_plus_rna", [1, 3]),
        ("svs_plus_mri", [0, 1]),
        ("svs_mri_rna", [0, 1, 3]),
    ]
    exp5_probs: Dict[Tuple[str, str], np.ndarray] = {
        (m[0], sc[0]): np.full(len(patient_ids), np.nan, dtype=np.float64)
        for m in models_spec
        for sc in drop_scenarios
    }
    exp6_probs: Dict[Tuple[str, str], np.ndarray] = {
        (m[0], sc[0]): np.full(len(patient_ids), np.nan, dtype=np.float64)
        for m in models_spec
        for sc in subset_scenarios
    }

    for f in range(5):
        val_fold = (f + 1) % 5
        test_idx = np.where(folds == f)[0]
        val_idx = np.where(folds == val_fold)[0]
        train_idx = np.where((folds != f) & (folds != val_fold))[0]

        # Fit TabularFeatureEncoders strictly on train_idx ONLY (zero leakage!)
        rna_enc = TabularFeatureEncoder(name=f"tcga_rna_f{f}", numeric_cols=rna_cols)
        rna_enc.fit(rna_aligned.iloc[train_idx][rna_cols])
        rna_mat = rna_enc.transform(rna_aligned[rna_cols])
        rna_t = torch.from_numpy(rna_mat)

        ehr_tr_sub = ehr_aligned.iloc[train_idx]
        ehr_tr_valid = ehr_tr_sub[ehr_tr_sub["Age"].notna()]
        ehr_enc = TabularFeatureEncoder(
            name=f"tcga_ehr_f{f}",
            numeric_cols=[c for c in ehr_num_cols if c in ehr_cols],
            categorical_cols=[c for c in ehr_cat_cols if c in ehr_cols],
            add_missing_indicators=True,
        )
        ehr_enc.fit(ehr_tr_valid[ehr_cols])
        ehr_mat = ehr_enc.transform(ehr_aligned[ehr_cols].fillna(0.0))
        ehr_t = torch.from_numpy(ehr_mat)
        mask_t = torch.from_numpy(mask_np)

        for key, ftype, label_name in models_spec:
            trained_m, scaler, tr_meta = _train_single_fold(
                fusion_type=ftype,
                fold_idx=f,
                svs_emb=svs_t,
                mri_emb=mri_t,
                ehr_x=ehr_t,
                rna_x=rna_t,
                mask=mask_t,
                labels=labels_t,
                train_idx=train_idx,
                val_idx=val_idx,
                seed=seed,
            )

            te_out = _predict_masked(
                trained_m,
                scaler,
                svs_t[test_idx],
                mri_t[test_idx],
                ehr_t[test_idx],
                rna_t[test_idx],
                mask_t[test_idx],
            )
            oof_store[key]["probs_raw"][test_idx] = te_out["probs_raw"]
            oof_store[key]["probs_cal"][test_idx] = te_out["probs_cal"]
            oof_store[key]["conf_weights"][test_idx] = te_out["conf_weights"]

            m_raw = compute_classification_metrics(y_all[test_idx], te_out["probs_raw"])
            cal_raw = compute_calibration_metrics(y_all[test_idx], te_out["probs_raw"])
            cal_scaled = compute_calibration_metrics(y_all[test_idx], te_out["probs_cal"])
            fold_rows.append(
                {
                    "experiment_id": key,
                    "model": label_name,
                    "fold": f,
                    "n_test": int(len(test_idx)),
                    "roc_auc": m_raw["roc_auc"],
                    "pr_auc": m_raw["pr_auc"],
                    "accuracy": m_raw["accuracy"],
                    "balanced_accuracy": m_raw["balanced_accuracy"],
                    "f1_score": m_raw["f1_score"],
                    "precision": m_raw["precision"],
                    "recall_sensitivity": m_raw["recall"],
                    "specificity": m_raw["specificity"],
                    "mcc": m_raw["mcc"],
                    "ece_uncalibrated": cal_raw["ece"],
                    "brier_uncalibrated": cal_raw["brier_score"],
                    "ece_calibrated": cal_scaled["ece"],
                    "brier_calibrated": cal_scaled["brier_score"],
                    "temperature": tr_meta["temperature"],
                }
            )

            # Exp 5: Single-modality drop evaluations on held-out test_idx
            for sc_name, drop_col in drop_scenarios:
                mod_m = mask_t[test_idx].clone()
                if drop_col is not None:
                    mod_m[:, drop_col] = False
                eligible = mod_m.any(dim=1).numpy()
                if np.any(eligible):
                    sc_out = _predict_masked(
                        trained_m,
                        scaler,
                        svs_t[test_idx][eligible],
                        mri_t[test_idx][eligible],
                        ehr_t[test_idx][eligible],
                        rna_t[test_idx][eligible],
                        mod_m[eligible],
                    )
                    exp5_probs[(key, sc_name)][test_idx[eligible]] = sc_out["probs_raw"]

            # Exp 6: Multi-missing / unimodal subset evaluations on held-out test_idx
            for sc_name, keep_cols in subset_scenarios:
                allowed = torch.zeros_like(mask_t[test_idx])
                for c in keep_cols:
                    allowed[:, c] = mask_t[test_idx][:, c]
                eligible = allowed.any(dim=1).numpy()
                if np.any(eligible):
                    sc_out = _predict_masked(
                        trained_m,
                        scaler,
                        svs_t[test_idx][eligible],
                        mri_t[test_idx][eligible],
                        ehr_t[test_idx][eligible],
                        rna_t[test_idx][eligible],
                        allowed[eligible],
                    )
                    exp6_probs[(key, sc_name)][test_idx[eligible]] = sc_out["probs_raw"]

    folds_df = pd.DataFrame(fold_rows)
    save_table(folds_df, out_dir, "track_a_cv_fold_metrics", formats=("csv",))

    # Build summary table (5-fold Mean +- SD + 95% OOF Bootstrap CI + Calibration)
    summary_rows: List[Dict[str, Any]] = []
    for key, _, label_name in models_spec:
        sub_f = folds_df[folds_df["experiment_id"] == key]
        p_raw = oof_store[key]["probs_raw"]
        p_cal = oof_store[key]["probs_cal"]
        oof_m = compute_classification_metrics(y_all, p_raw)
        oof_cal_raw = compute_calibration_metrics(y_all, p_raw)
        oof_cal_ts = compute_calibration_metrics(y_all, p_cal)
        _, auc_low, auc_high = compute_bootstrap_confidence_interval(
            y_all, p_raw, lambda yt, yp: compute_classification_metrics(yt, yp)["roc_auc"], n_resamples=1000, seed=seed
        )
        _, acc_low, acc_high = compute_bootstrap_confidence_interval(
            y_all, p_raw, lambda yt, yp: compute_classification_metrics(yt, yp)["accuracy"], n_resamples=1000, seed=seed
        )
        summary_rows.append(
            {
                "experiment_id": key,
                "model": label_name,
                "n_patients": len(patient_ids),
                "cv_roc_auc_mean": round(float(sub_f["roc_auc"].mean()), 4),
                "cv_roc_auc_sd": round(float(sub_f["roc_auc"].std(ddof=1)), 4),
                "oof_roc_auc": round(float(oof_m["roc_auc"]), 4),
                "oof_roc_auc_ci95_low": round(auc_low, 4),
                "oof_roc_auc_ci95_high": round(auc_high, 4),
                "cv_pr_auc_mean": round(float(sub_f["pr_auc"].mean()), 4),
                "cv_pr_auc_sd": round(float(sub_f["pr_auc"].std(ddof=1)), 4),
                "cv_accuracy_mean": round(float(sub_f["accuracy"].mean()), 4),
                "cv_accuracy_sd": round(float(sub_f["accuracy"].std(ddof=1)), 4),
                "oof_accuracy_ci95_low": round(acc_low, 4),
                "oof_accuracy_ci95_high": round(acc_high, 4),
                "cv_f1_mean": round(float(sub_f["f1_score"].mean()), 4),
                "cv_f1_sd": round(float(sub_f["f1_score"].std(ddof=1)), 4),
                "cv_bal_acc_mean": round(float(sub_f["balanced_accuracy"].mean()), 4),
                "oof_ece_raw": round(float(oof_cal_raw["ece"]), 4),
                "oof_ece_temp_scaled": round(float(oof_cal_ts["ece"]), 4),
                "oof_brier_raw": round(float(oof_cal_raw["brier_score"]), 4),
                "oof_brier_temp_scaled": round(float(oof_cal_ts["brier_score"]), 4),
                "oof_nll_raw": round(float(oof_cal_raw["nll"]), 4),
                "oof_nll_temp_scaled": round(float(oof_cal_ts["nll"]), 4),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    save_table(summary_df, out_dir, "exp2_4_track_a_cv_summary", formats=("csv",))

    # Paired DeLong & McNemar statistical comparisons on OOF n=122 predictions
    stat_rows: List[Dict[str, Any]] = []
    p_prop = oof_store["exp4_proposed_masked"]["probs_raw"]
    for base_key, _, base_label in models_spec[:2]:
        p_base = oof_store[base_key]["probs_raw"]
        dl = delong_roc_test(y_all, p_prop, p_base)
        mc = mcnemar_test(y_all, (p_prop >= 0.5).astype(int), (p_base >= 0.5).astype(int))
        stat_rows.append(
            {
                "comparison": f"exp4_proposed vs {base_key}",
                "auc_proposed": round(dl["auc_a"], 4),
                "auc_baseline": round(dl["auc_b"], 4),
                "delta_auc": round(dl["delta_auc"], 4),
                "delong_z": round(dl["z_stat"], 4),
                "delong_p_value": round(dl["p_value"], 6),
                "mcnemar_chi2": round(mc["chi2"], 4),
                "mcnemar_p_value": round(mc["p_value"], 6),
                "proposed_only_right_n10": int(mc["n10"]),
                "baseline_only_right_n01": int(mc["n01"]),
            }
        )
    stat_df = pd.DataFrame(stat_rows)
    save_table(stat_df, out_dir, "track_a_statistical_tests", formats=("csv",))

    # Aggregate Exp 5 & Exp 6 tables
    exp5_rows: List[Dict[str, Any]] = []
    for key, _, label_name in models_spec:
        for sc_name, _ in drop_scenarios:
            probs = exp5_probs[(key, sc_name)]
            valid = ~np.isnan(probs)
            m = compute_classification_metrics(y_all[valid], probs[valid])
            cal = compute_calibration_metrics(y_all[valid], probs[valid])
            exp5_rows.append(
                {
                    "experiment_id": key,
                    "model": label_name,
                    "scenario": sc_name,
                    "n_eligible": int(np.sum(valid)),
                    "roc_auc": round(float(m["roc_auc"]), 4),
                    "pr_auc": round(float(m["pr_auc"]), 4),
                    "accuracy": round(float(m["accuracy"]), 4),
                    "f1_score": round(float(m["f1_score"]), 4),
                    "brier_score": round(float(cal["brier_score"]), 4),
                    "ece": round(float(cal["ece"]), 4),
                }
            )
    exp5_df = pd.DataFrame(exp5_rows)
    save_table(exp5_df, out_dir, "exp5_single_modality_drop", formats=("csv",))

    exp6_rows: List[Dict[str, Any]] = []
    for key, _, label_name in models_spec:
        for sc_name, _ in subset_scenarios:
            probs = exp6_probs[(key, sc_name)]
            valid = ~np.isnan(probs)
            m = compute_classification_metrics(y_all[valid], probs[valid])
            cal = compute_calibration_metrics(y_all[valid], probs[valid])
            exp6_rows.append(
                {
                    "experiment_id": key,
                    "model": label_name,
                    "scenario": sc_name,
                    "n_eligible": int(np.sum(valid)),
                    "roc_auc": round(float(m["roc_auc"]), 4),
                    "pr_auc": round(float(m["pr_auc"]), 4),
                    "accuracy": round(float(m["accuracy"]), 4),
                    "f1_score": round(float(m["f1_score"]), 4),
                    "brier_score": round(float(cal["brier_score"]), 4),
                    "ece": round(float(cal["ece"]), 4),
                }
            )
    exp6_df = pd.DataFrame(exp6_rows)
    save_table(exp6_df, out_dir, "exp6_multi_missing_fallback", formats=("csv",))

    # Plot Exp 5 & 6 grouped ROC-AUC comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, df_sub, title in (
        (axes[0], exp5_df, "Exp 5: Single-Modality Drop (TCGA-122 OOF)"),
        (axes[1], exp6_df, "Exp 6: Multi-Missing Fallback (TCGA-122 OOF)"),
    ):
        for key, _, short_lbl in (
            ("exp2_concat_baseline", "concat", "Concat (Zero-Pad)"),
            ("exp3_late_fusion", "late", "Late Fusion"),
            ("exp4_proposed_masked", "prop", "Proposed Masked+Drop"),
        ):
            s = df_sub[df_sub["experiment_id"] == key]
            ax.plot(s["scenario"], s["roc_auc"], marker="o", linewidth=1.8, label=short_lbl)
        ax.set_title(title)
        ax.set_ylabel("Out-of-Fold ROC-AUC")
        ax.tick_params(axis="x", rotation=28)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, fig_dir, "exp5_6_missing_modality_robustness", dpi=300, formats=("png", "pdf"))

    return {"summary": summary_rows, "stats": stat_rows}


def run_track_b_busi_noise(
    config: Dict[str, Any],
    manifest_df: pd.DataFrame,
    out_dir: Path,
    fig_dir: Path,
    seed: int = 42,
) -> pd.DataFrame:
    """Execute Exp 7: BUSI ultrasound test set (n=116) robustness across Gaussian, Salt&Pepper, Speckle."""
    ckpt_path = resolve_project_path(config.get("paths", {}).get("checkpoints_dir", "outputs/checkpoints")) / "phase3" / "ultrasound" / "best_model.pt"
    model = UltrasoundClassifier(in_channels=1, d_embed=128)
    model.load_state_dict(_extract_state_dict(ckpt_path), strict=True)
    model.eval()

    busi_test = manifest_df[
        (manifest_df["modality"].astype(str).str.lower() == "ultrasound")
        & (manifest_df["split"].astype(str).str.lower() == "test")
    ].sort_values("sample_id").reset_index(drop=True)

    images = torch.stack(
        [
            preprocess_modality_image(resolve_project_path(fp), modality="ultrasound", config=config, augment=False)
            for fp in busi_test["file_path"].tolist()
        ],
        dim=0,
    )
    y_true = busi_test["label"].to_numpy(dtype=np.int64)

    sweeps = [
        ("gaussian", [0.0, 0.05, 0.10, 0.20, 0.30]),
        ("salt_pepper", [0.0, 0.02, 0.05, 0.10]),
        ("speckle", [0.0, 0.10, 0.20, 0.35]),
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
                }
            )

    df_out = pd.DataFrame(rows)
    save_table(df_out, out_dir, "exp7_busi_ultrasound_noise", formats=("csv",))

    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for ntype, label in (("gaussian", "Gaussian (sigma)"), ("salt_pepper", "Salt & Pepper (p)"), ("speckle", "Speckle (sigma)")):
        sub = df_out[df_out["noise_type"] == ntype]
        ax.plot(sub["severity"], sub["roc_auc"], marker="o", linewidth=1.8, label=label)
    ax.set_xlabel("Perturbation Severity")
    ax.set_ylabel("BUSI Test ROC-AUC (n=116)")
    ax.set_title("Exp 7: Ultrasound Noise Degradation Curve")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, fig_dir, "exp7_busi_noise_curve", dpi=300, formats=("png", "pdf"))
    return df_out


def run_exp9_profiling(out_dir: Path) -> pd.DataFrame:
    """Execute Exp 9: Genuine parameter counts, weight MB, MFLOPs/GFLOPs, and CPU latency."""
    profiler_targets: List[Tuple[str, nn.Module, Tuple[Any, ...]]] = [
        ("expert_mammography", MammographyClassifier(in_channels=1, d_embed=128), (torch.randn(1, 1, 224, 224),)),
        ("expert_ultrasound", UltrasoundClassifier(in_channels=1, d_embed=128), (torch.randn(1, 1, 224, 224),)),
        ("expert_histopathology", HistopathologyClassifier(in_channels=3, d_embed=128), (torch.randn(1, 3, 224, 224),)),
        ("expert_mri", MRIClassifier(in_channels=1, d_embed=128), (torch.randn(1, 1, 224, 224),)),
        ("expert_clinical_wbcd", ClinicalDiagnosticMLP(in_features=30, d_embed=128), (torch.randn(1, 30),)),
        ("expert_ehr_brca", EHRExpertMLP(in_features=33, d_embed=128), (torch.randn(1, 33),)),
        ("expert_genomic_gse45827", GenomicExpertNetwork(in_features=54675, latent_dim=128), (torch.randn(1, 54675),)),
        ("encoder_tcga_rna_cnv", GenomicMicroarrayEncoder(in_features=331, d_embed=128), (torch.randn(1, 331),)),
        ("encoder_tcga_ehr", TCGAEHREncoder(in_features=33, d_embed=128), (torch.randn(1, 33),)),
    ]

    rows: List[Dict[str, Any]] = []
    for name, mod, dummy_args in profiler_targets:
        mod.eval()
        p_info = ModelProfiler.count_parameters(mod)
        fl_info = ModelProfiler.profile_macs_flops(mod, *dummy_args)
        lat_info = ModelProfiler.benchmark_latency(lambda m=mod, x=dummy_args: m(*x), warmup_runs=3, measure_runs=15)
        rows.append(
            {
                "component": name,
                "total_params": p_info["total_parameters"],
                "params_m": round(p_info["total_parameters"] / 1e6, 4),
                "weight_mb": p_info["weight_memory_mb"],
                "total_macs": int(fl_info["total_macs"]),
                "mflops": fl_info["mflops"],
                "gflops": fl_info["gflops"],
                "cpu_mean_ms": lat_info["mean_ms"],
                "cpu_p95_ms": lat_info["p95_ms"],
            }
        )

    # Profile Track A Fusion Heads (4 modalities x 128-D latent tokens) + 7-Modality Fusion Core
    fusion_targets: List[Tuple[str, nn.Module, Tuple[Any, ...]]] = [
        (
            "exp2_concat_fusion_tcga4",
            ConcatFusionNet(num_modalities=4, d_embed=128),
            (torch.randn(1, 4, 128), torch.ones(1, 4, dtype=torch.bool)),
        ),
        (
            "exp3_late_fusion_tcga4",
            LateFusionEnsemble(num_modalities=4, d_embed=128),
            (torch.randn(1, 4, 128), torch.ones(1, 4, dtype=torch.bool)),
        ),
        (
            "exp4_masked_attn_tcga4",
            BreastCancerMultimodalFusionNetwork(num_modalities=4, load_pretrained_experts=False).cpu(),
            (torch.randn(1, 4, 128), torch.ones(1, 4, dtype=torch.bool)),
        ),
        (
            "proposed_masked_attn_full7_core",
            BreastCancerMultimodalFusionNetwork(num_modalities=7, load_pretrained_experts=False).cpu(),
            (torch.randn(1, 7, 128), torch.ones(1, 7, dtype=torch.bool)),
        ),
    ]
    for name, mod, dummy_args in fusion_targets:
        mod.eval()
        if isinstance(mod, BreastCancerMultimodalFusionNetwork):
            # Profile fusion-core trainable parameters excluding frozen experts
            core_mods = [mod.token_embedding, mod.confidence_weighting, mod.fusion_transformer, mod.classifier]
            core_params = sum(p.numel() for cm in core_mods for p in cm.parameters())
            weight_mb = round((core_params * 4) / (1024**2), 3)

            class _CoreWrap(nn.Module):
                def __init__(self, inner: BreastCancerMultimodalFusionNetwork) -> None:
                    super().__init__()
                    self.inner = inner
                def forward(self, t: torch.Tensor, mk: torch.Tensor) -> Any:
                    return self.inner.forward_from_latent(t, mk)

            core = _CoreWrap(mod)
            core.eval()
            fl_info = ModelProfiler.profile_macs_flops(core, *dummy_args)
            lat_info = ModelProfiler.benchmark_latency(lambda c=core, x=dummy_args: c(*x), warmup_runs=3, measure_runs=15)
            rows.append(
                {
                    "component": name,
                    "total_params": int(core_params),
                    "params_m": round(core_params / 1e6, 4),
                    "weight_mb": weight_mb,
                    "total_macs": int(fl_info["total_macs"]),
                    "mflops": fl_info["mflops"],
                    "gflops": fl_info["gflops"],
                    "cpu_mean_ms": lat_info["mean_ms"],
                    "cpu_p95_ms": lat_info["p95_ms"],
                }
            )
        else:
            p_info = ModelProfiler.count_parameters(mod)
            fl_info = ModelProfiler.profile_macs_flops(mod, *dummy_args)
            lat_info = ModelProfiler.benchmark_latency(lambda m=mod, x=dummy_args: m(*x), warmup_runs=3, measure_runs=15)
            rows.append(
                {
                    "component": name,
                    "total_params": p_info["total_parameters"],
                    "params_m": round(p_info["total_parameters"] / 1e6, 4),
                    "weight_mb": p_info["weight_memory_mb"],
                    "total_macs": int(fl_info["total_macs"]),
                    "mflops": fl_info["mflops"],
                    "gflops": fl_info["gflops"],
                    "cpu_mean_ms": lat_info["mean_ms"],
                    "cpu_p95_ms": lat_info["p95_ms"],
                }
            )

    df_prof = pd.DataFrame(rows)
    save_table(df_prof, out_dir, "exp9_model_profiling", formats=("csv",))
    return df_prof


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Execute Phase 5 Exp 2-7 and Exp 9 cleanly.")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    setup_logging_from_config(config)
    seed = int(config.get("project", {}).get("random_seed", 42))
    set_deterministic_seed(seed=seed, deterministic_algorithms=True)
    _ = get_device("cpu")

    out_dir = ensure_dir(resolve_project_path("outputs/phase5_multimodal"))
    fig_dir = ensure_dir(resolve_project_path("outputs/figures/phase5_multimodal"))
    manifest_df = pd.read_parquet(resolve_project_path("outputs/tables/curated_master_manifest.parquet"))

    track_a_res = run_track_a_cv(config, manifest_df, out_dir, fig_dir, seed=seed)
    busi_df = run_track_b_busi_noise(config, manifest_df, out_dir, fig_dir, seed=seed)
    prof_df = run_exp9_profiling(out_dir)

    save_json(
        {
            "track_a_cv_summary": track_a_res["summary"],
            "track_a_stats": track_a_res["stats"],
            "exp7_busi_rows": len(busi_df),
            "exp9_profiled_models": len(prof_df),
        },
        out_dir / "phase5_multimodal_summary.json",
    )
    print("PHASE 5 MULTIMODAL EXPERIMENTS (EXP 2-7, 9) COMPLETED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
