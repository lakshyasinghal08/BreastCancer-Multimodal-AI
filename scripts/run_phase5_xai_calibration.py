"""Phase 5: Multimodal XAI (Spatial, Modality, Tabular SHAP), Faithfulness, Calibration & 3-Tier Triage."""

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
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_phase3_fusion import _build_fold_tensors
from src.calibration import TemperatureScaler, compute_calibration_metrics, reliability_curve_bins
from src.evaluation import evaluate_modality_faithfulness
from src.explainability import (
    GradCAM,
    GradCAMPlusPlus,
    compute_mc_dropout_uncertainty,
    compute_permutation_shap,
    find_target_vision_layer,
)
from src.models import (
    ClinicalDiagnosticMLP,
    HistopathologyClassifier,
    MRIClassifier,
    MammographyClassifier,
    UltrasoundClassifier,
    Unified7ModalityFusionNet,
)
from src.preprocessing.image import preprocess_modality_image
from src.preprocessing.tabular import (
    TabularFeatureEncoder,
    load_clinical_wbcd_dataframe,
    load_ehr_brca_dataframe,
)
from src.utils.config import load_config
from src.utils.export import save_figure, save_table
from src.utils.logging import setup_logging_from_config
from src.utils.paths import ensure_dir, resolve_project_path
from src.utils.reproducibility import set_deterministic_seed


def _load_7mod_fold(ckpt_path: Path) -> Tuple[Unified7ModalityFusionNet, Dict[str, Any]]:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net = Unified7ModalityFusionNet(
        d_embed=128,
        attn_dim=64,
        dropout=0.25,
        modality_dropout_prob=0.25,
        ehr_in_features=int(payload["ehr_in_features"]),
        rna_in_features=int(payload["rna_in_features"]),
    )
    net.load_state_dict(payload["model_state_dict"], strict=True)
    net.eval()
    return net, payload


def _run_spatial_gradcam(config: Dict[str, Any], manifest_df: pd.DataFrame, exp_root: Path, xai_dir: Path) -> List[Path]:
    """Generate real Grad-CAM and Grad-CAM++ overlays on CBIS-DDSM, BUSI, IDC, and TCGA MRI test images."""
    vision_specs: List[Tuple[str, nn.Module, str, str]] = [
        ("mammography", MammographyClassifier(in_channels=1, d_embed=128), "mammography", "CBIS-DDSM"),
        ("ultrasound", UltrasoundClassifier(in_channels=1, d_embed=128), "ultrasound", "Dataset_BUSI_with_GT"),
        ("histopathology_idc", HistopathologyClassifier(in_channels=3, d_embed=128), "histopathology", "Histopathology"),
        ("mri", MRIClassifier(in_channels=1, d_embed=128), "mri", "Vision_Genomic_Fusion"),
    ]
    saved_paths: List[Path] = []

    for mod_dir, net, manifest_mod, ds_name in vision_specs:
        sd = torch.load(exp_root / "unimodal" / mod_dir / "best_model.pt", map_location="cpu", weights_only=False)
        net.load_state_dict(sd.get("model_state_dict", sd), strict=True)
        net.eval()

        sub = manifest_df[
            (manifest_df["modality"].astype(str).str.lower() == manifest_mod)
            & (manifest_df["dataset_name"].astype(str) == ds_name)
            & (manifest_df["split"].astype(str).str.lower() == "test")
            & (~manifest_df["is_corrupted"].astype(bool))
        ]
        pos_sub = sub[sub["label"] == 1].sort_values("sample_id")
        target_row = pos_sub.iloc[0] if not pos_sub.empty else sub.sort_values("sample_id").iloc[0]

        img_path = resolve_project_path(str(target_row["file_path"]))
        img_t = preprocess_modality_image(img_path, modality=manifest_mod, config=config, augment=False).unsqueeze(0)

        target_layer = find_target_vision_layer(net)
        gcam = GradCAM(net, target_layer)
        gcam_pp = GradCAMPlusPlus(net, target_layer)
        try:
            hm_gc = gcam.generate(img_t, target_index=1)
            hm_gcpp = gcam_pp.generate(img_t, target_index=1)
        finally:
            gcam.close()
            gcam_pp.close()

        arr = img_t[0].detach().cpu().numpy()
        disp = np.clip((np.transpose(arr, (1, 2, 0)) * 0.5 + 0.5) if arr.shape[0] == 3 else (arr[0] * 0.5 + 0.5), 0.0, 1.0)
        cmap_base = None if arr.shape[0] == 3 else "gray"

        fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
        axes[0].imshow(disp, cmap=cmap_base)
        axes[0].set_title(f"{ds_name} ({target_row['patient_id']})")
        axes[1].imshow(disp, cmap=cmap_base)
        axes[1].imshow(hm_gc, cmap="jet", alpha=0.45)
        axes[1].set_title("Grad-CAM")
        axes[2].imshow(disp, cmap=cmap_base)
        axes[2].imshow(hm_gcpp, cmap="jet", alpha=0.45)
        axes[2].set_title("Grad-CAM++")
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        res = save_figure(fig, xai_dir, f"gradcam_{mod_dir}", dpi=300, formats=("png",))
        saved_paths.append(res["png"])

    return saved_paths


def _run_tabular_shap(
    manifest_df: pd.DataFrame,
    exp_root: Path,
    fold0_net: Unified7ModalityFusionNet,
    fd0: Dict[str, Any],
    use_pca16: bool,
    xai_dir: Path,
    seed: int = 42,
) -> None:
    """Compute Permutation SHAP on WBCD Clinical, TCGA EHR-33, and TCGA RNA_CNV."""
    # 1) WBCD Clinical (30 features)
    clin_df, clin_cols = load_clinical_wbcd_dataframe(resolve_project_path("datasets/Clinical/data.csv"))
    clin_df["patient_id"] = clin_df["id"].apply(lambda x: f"CLIN_{str(x).strip()}")
    clin_man = manifest_df[manifest_df["modality"] == "clinical"].merge(clin_df[["patient_id"] + clin_cols], on="patient_id", how="inner")
    clin_tr = clin_man[clin_man["split"] == "train"]
    clin_te = clin_man[clin_man["split"] == "test"].reset_index(drop=True)
    c_enc = TabularFeatureEncoder("wbcd_shap", numeric_cols=clin_cols).fit(clin_tr[clin_cols])
    x_clin_tr = torch.from_numpy(c_enc.transform(clin_tr[clin_cols]))
    x_clin_te = torch.from_numpy(c_enc.transform(clin_te[clin_cols].iloc[:30]))

    clin_net = ClinicalDiagnosticMLP(in_features=30, d_embed=128)
    sd_c = torch.load(exp_root / "unimodal" / "clinical_wbcd" / "best_model.pt", map_location="cpu", weights_only=False)
    clin_net.load_state_dict(sd_c.get("model_state_dict", sd_c), strict=True)
    clin_net.eval()

    clin_shap = compute_permutation_shap(
        lambda x: F.softmax(clin_net(x)[0], dim=-1)[:, 1], x_clin_te, x_clin_tr, n_permutations=24, seed=seed
    )
    clin_imp = pd.DataFrame(
        {
            "feature": clin_cols,
            "mean_abs_shap": np.mean(np.abs(clin_shap), axis=0),
            "mean_signed_shap": np.mean(clin_shap, axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    save_table(clin_imp, xai_dir, "shap_clinical_wbcd", formats=("csv",))

    top10_c = clin_imp.head(10).iloc[::-1]
    fig_c, ax_c = plt.subplots(figsize=(7.2, 4.2))
    ax_c.barh(top10_c["feature"], top10_c["mean_abs_shap"], color="#1f77b4")
    ax_c.set_xlabel("Mean |Shapley Attribution|")
    ax_c.set_title("Permutation SHAP — WBCD Clinical (Top 10)")
    fig_c.tight_layout()
    save_figure(fig_c, xai_dir, "shap_clinical_wbcd", dpi=300, formats=("png",))

    # 2) TCGA EHR (recover exact fold-0 output column names from TabularFeatureEncoder)
    te0 = torch.from_numpy(fd0["test_idx"])
    tr0 = fd0["train_idx"]
    pids_all = np.asarray(fd0["patient_id"])
    ehr_raw = load_ehr_brca_dataframe(resolve_project_path("datasets/EHR/BRCA.csv"), drop_missing_targets=False, deduplicate=True)
    ehr_raw["Patient_ID"] = ehr_raw["Patient_ID"].astype(str).str.strip()
    ehr_num_cols = ["Age", "Protein1", "Protein2", "Protein3", "Protein4"]
    ehr_cat_cols = ["Gender", "Tumour_Stage", "Histology", "ER status", "PR status", "HER2 status", "Surgery_type"]
    ehr_cols = [c for c in ehr_num_cols + ehr_cat_cols if c in ehr_raw.columns]
    ehr_aligned = pd.DataFrame({"Patient_ID": pids_all}).merge(
        ehr_raw[["Patient_ID"] + ehr_cols].drop_duplicates(subset=["Patient_ID"]), on="Patient_ID", how="left"
    )
    ehr_tr_valid = ehr_aligned.iloc[tr0]
    ehr_tr_valid = ehr_tr_valid[ehr_tr_valid["Age"].notna()]
    ehr_enc = TabularFeatureEncoder(
        "ehr_f0_names",
        numeric_cols=[c for c in ehr_num_cols if c in ehr_cols],
        categorical_cols=[c for c in ehr_cat_cols if c in ehr_cols],
        add_missing_indicators=True,
    ).fit(ehr_tr_valid[ehr_cols])
    ehr_feat_names = list(ehr_enc.output_feature_names)[: int(fd0["raw_ehr"].shape[1])]
    if len(ehr_feat_names) < int(fd0["raw_ehr"].shape[1]):
        ehr_feat_names.extend([f"ehr_col_{i}" for i in range(len(ehr_feat_names), int(fd0["raw_ehr"].shape[1]))])

    tok_mean0 = fd0["tokens_7"][te0].mean(dim=0, keepdim=True)
    rna_mean0 = fd0["raw_rna"][te0].mean(dim=0, keepdim=True)
    ehr_mean0 = fd0["raw_ehr"][te0].mean(dim=0, keepdim=True)
    mk_ehr = torch.tensor([[False, False, True, True, False, True, True]], dtype=torch.bool)

    ehr_shap = compute_permutation_shap(
        lambda x_e: F.softmax(
            fold0_net(
                tok_mean0.expand(len(x_e), -1, -1),
                mk_ehr.expand(len(x_e), -1),
                task_type="t_stage",
                raw_ehr=x_e,
                raw_rna=rna_mean0.expand(len(x_e), -1),
            )["logits"],
            dim=-1,
        )[:, 1],
        fd0["raw_ehr"][te0][:12],
        fd0["raw_ehr"][torch.from_numpy(tr0)],
        n_permutations=16,
        seed=seed,
    )
    ehr_imp = pd.DataFrame(
        {
            "feature": ehr_feat_names,
            "mean_abs_shap": np.mean(np.abs(ehr_shap), axis=0),
            "mean_signed_shap": np.mean(ehr_shap, axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    save_table(ehr_imp.head(15), xai_dir, "shap_tcga_ehr", formats=("csv",))

    top10_e = ehr_imp.head(10).iloc[::-1]
    fig_e, ax_e = plt.subplots(figsize=(7.6, 4.2))
    ax_e.barh(top10_e["feature"], top10_e["mean_abs_shap"], color="#ff7f0e")
    ax_e.set_xlabel("Mean |Shapley Attribution|")
    ax_e.set_title("Permutation SHAP — TCGA EHR Features (Top 10)")
    fig_e.tight_layout()
    save_figure(fig_e, xai_dir, "shap_tcga_ehr", dpi=300, formats=("png",))

    # 3) TCGA RNA_CNV
    if use_pca16:
        rna_names = [f"RNA_CNV_PC{i + 1}" for i in range(int(fd0["raw_rna"].shape[1]))]
    else:
        rna_raw_df = pd.read_csv(resolve_project_path("datasets/Vision_Genomic_Fusion/RNA_CNV_ModelReady.csv"), nrows=1)
        rna_names = [c for c in rna_raw_df.columns if c != "Patient_ID"]

    mk_rna = torch.tensor([[False, False, True, True, False, False, True]], dtype=torch.bool)
    rna_shap = compute_permutation_shap(
        lambda x_r: F.softmax(
            fold0_net(
                tok_mean0.expand(len(x_r), -1, -1),
                mk_rna.expand(len(x_r), -1),
                task_type="t_stage",
                raw_ehr=ehr_mean0.expand(len(x_r), -1),
                raw_rna=x_r,
            )["logits"],
            dim=-1,
        )[:, 1],
        fd0["raw_rna"][te0][:12],
        fd0["raw_rna"][torch.from_numpy(tr0)],
        n_permutations=24 if use_pca16 else 8,
        seed=seed,
    )
    rna_imp = pd.DataFrame(
        {
            "feature": rna_names,
            "mean_abs_shap": np.mean(np.abs(rna_shap), axis=0),
            "mean_signed_shap": np.mean(rna_shap, axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    save_table(rna_imp.head(20), xai_dir, "shap_tcga_rna_cnv", formats=("csv",))

    top_r = rna_imp.head(16).iloc[::-1]
    fig_r, ax_r = plt.subplots(figsize=(7.4, 4.6))
    ax_r.barh(top_r["feature"], top_r["mean_abs_shap"], color="#9467bd")
    ax_r.set_xlabel("Mean |Shapley Attribution|")
    ax_r.set_title(f"Permutation SHAP — TCGA RNA_CNV ({'PCA-16' if use_pca16 else 'Raw-331'})")
    fig_r.tight_layout()
    save_figure(fig_r, xai_dir, "shap_tcga_rna_cnv", dpi=300, formats=("png",))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Execute Phase 5 XAI, faithfulness, calibration, and triage.")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    setup_logging_from_config(config)
    seed = int(config.get("project", {}).get("random_seed", 42))
    set_deterministic_seed(seed=seed, deterministic_algorithms=True)

    exp_root = resolve_project_path("outputs/final_experiments")
    eval_dir = ensure_dir(exp_root / "evaluation")
    xai_dir = ensure_dir(eval_dir / "xai")
    mm_dir = exp_root / "multimodal"
    cache_dir = exp_root / "phase2_embeddings"
    manifest_df = pd.read_parquet(resolve_project_path("outputs/tables/curated_master_manifest.parquet"))

    # 1. Spatial Grad-CAM & Grad-CAM++ across all 4 imaging cohorts
    _run_spatial_gradcam(config, manifest_df, exp_root, xai_dir)

    # 2. Load saved 5-fold Unified7ModalityFusionNet models & caches
    fold_models: List[Unified7ModalityFusionNet] = []
    fold_temps: List[float] = []
    use_pca16 = True
    for f in range(5):
        net_f, pay_f = _load_7mod_fold(mm_dir / "proposed_folds" / f"fold_{f}_model.pt")
        fold_models.append(net_f)
        fold_temps.append(float(pay_f["temperature"]))
        use_pca16 = str(pay_f.get("rna_representation", "pca_16")) == "pca_16"

    fold_data = [_build_fold_tensors(cache_dir / f"tcga_fold_{f}_embeddings.pt", use_pca16=use_pca16) for f in range(5)]
    y_all = fold_data[0]["y"].numpy()
    pids = fold_data[0]["patient_id"]
    n_tot = len(y_all)

    # 3. Tabular Permutation SHAP
    _run_tabular_shap(manifest_df, exp_root, fold_models[0], fold_data[0], use_pca16, xai_dir, seed=seed)

    # 4. Modality-Level Attention Weights + Faithfulness + Calibration + MC Dropout + Triage across OOF folds
    oof_probs_raw = np.zeros(n_tot, dtype=np.float64)
    oof_probs_cal = np.zeros(n_tot, dtype=np.float64)
    oof_weights = np.zeros((n_tot, 7), dtype=np.float64)
    oof_masks = np.zeros((n_tot, 7), dtype=bool)
    oof_mc_std = np.zeros(n_tot, dtype=np.float64)
    oof_mc_var = np.zeros(n_tot, dtype=np.float64)
    oof_mc_ent = np.zeros(n_tot, dtype=np.float64)
    oof_mc_mi = np.zeros(n_tot, dtype=np.float64)

    faith_rows: List[Dict[str, Any]] = []
    tcga_slots = (2, 3, 5, 6)
    tcga_names = ("histopathology", "mri", "ehr", "rna_cnv")

    for f in range(5):
        fd = fold_data[f]
        te_idx = fd["test_idx"]
        te_t = torch.from_numpy(te_idx)
        m_te = fd["mask_7"][te_t]
        t_te = fd["tokens_7"][te_t]
        ehr_te = fd["raw_ehr"][te_t]
        rna_te = fd["raw_rna"][te_t]
        model = fold_models[f]
        model.eval()

        with torch.no_grad():
            out = model(t_te, m_te, task_type="t_stage", raw_ehr=ehr_te, raw_rna=rna_te)
            logits_np = out["logits"].numpy()
            p_r = F.softmax(out["logits"], dim=-1)[:, 1].numpy()
            w_np = out["confidence_weights"].numpy()

        scaler = TemperatureScaler(initial_temperature=fold_temps[f])
        p_c = scaler.predict_proba(logits_np)

        # Assert zero weight on every absent modality
        absent_m = ~m_te.numpy()
        assert np.max(np.abs(w_np[absent_m])) == 0.0, f"Non-zero weight detected on absent modality in fold {f}"

        oof_probs_raw[te_idx] = p_r
        oof_probs_cal[te_idx] = p_c
        oof_weights[te_idx] = w_np
        oof_masks[te_idx] = m_te.numpy()

        # MC Dropout (M = 20 stochastic forward passes)
        mc = compute_mc_dropout_uncertainty(
            lambda m=model, tt=t_te, mt=m_te, et=ehr_te, rt=rna_te: F.softmax(
                m(tt, mt, task_type="t_stage", raw_ehr=et, raw_rna=rt)["logits"], dim=-1
            )[:, 1].numpy(),
            model=model,
            n_passes=20,
            seed=seed + f,
        )
        oof_mc_std[te_idx] = mc["mc_std"]
        oof_mc_var[te_idx] = mc["mc_variance"]
        oof_mc_ent[te_idx] = mc["predictive_entropy"]
        oof_mc_mi[te_idx] = mc["mutual_information"]

        # Quantitative XAI Faithfulness on fold test set (passing active 4 TCGA slots cleanly)
        def _faith_pred(
            sub_m4: torch.Tensor,
            mdl: Unified7ModalityFusionNet = model,
            tt: torch.Tensor = t_te,
            et: torch.Tensor = ehr_te,
            rt: torch.Tensor = rna_te,
        ) -> Tuple[np.ndarray, np.ndarray]:
            full_m7 = torch.zeros((len(sub_m4), 7), dtype=torch.bool)
            for j, slot_idx in enumerate(tcga_slots):
                full_m7[:, slot_idx] = sub_m4[:, j]
            with torch.no_grad():
                o = mdl(tt, full_m7, task_type="t_stage", raw_ehr=et, raw_rna=rt)
                return (
                    F.softmax(o["logits"], dim=-1)[:, 1].numpy(),
                    o["confidence_weights"][:, list(tcga_slots)].numpy(),
                )

        f_res = evaluate_modality_faithfulness(_faith_pred, m_te[:, list(tcga_slots)], tcga_names)
        for r in f_res["rows"]:
            r_c = dict(r)
            r_c["patient_id"] = str(pids[int(te_idx[r["sample_index"]])])
            r_c["fold"] = f
            faith_rows.append(r_c)

    # Save modality attention summary (programmatically assert max_weight_when_absent == 0.0)
    w_rows = []
    for slot_idx, mod_name in zip(tcga_slots, tcga_names):
        pres = oof_weights[oof_masks[:, slot_idx], slot_idx]
        abse = oof_weights[~oof_masks[:, slot_idx], slot_idx]
        max_abs = float(np.max(np.abs(abse))) if len(abse) > 0 else 0.0
        assert max_abs == 0.0, f"Gate weight non-zero when missing for {mod_name}: {max_abs}"
        w_rows.append(
            {
                "modality": mod_name,
                "n_present": int(len(pres)),
                "mean_weight_when_present": round(float(np.mean(pres)), 4),
                "std_weight_when_present": round(float(np.std(pres, ddof=1)), 4),
                "n_absent": int(len(abse)),
                "max_weight_when_absent": max_abs,
            }
        )
    w_df = pd.DataFrame(w_rows)
    save_table(w_df, xai_dir, "modality_attention_weights", formats=("csv",))

    fig_w, ax_w = plt.subplots(figsize=(6.2, 4.0))
    ax_w.bar(w_df["modality"], w_df["mean_weight_when_present"], yerr=w_df["std_weight_when_present"], capsize=4, color=["#2ca02c", "#1f77b4", "#ff7f0e", "#9467bd"])
    ax_w.set_ylabel("Mean Attention Weight (Present)")
    ax_w.set_title("Modality Attention Weights Across 5 Folds (w_absent == 0.0)")
    ax_w.grid(axis="y", alpha=0.3)
    fig_w.tight_layout()
    save_figure(fig_w, xai_dir, "modality_attention_weights", dpi=300, formats=("png",))

    # Save faithfulness summary (assert |ΔP|(w_max) > |ΔP|(w_min))
    faith_df = pd.DataFrame(faith_rows)
    n_f = len(faith_df)
    mean_dmax = float(faith_df["abs_delta_p_drop_max"].mean())
    mean_dmin = float(faith_df["abs_delta_p_drop_min"].mean())
    faith_summary = pd.DataFrame(
        [
            {
                "perturbation": "mask_highest_weighted_modality (w_max)",
                "n_eligible": n_f,
                "mean_abs_delta_p": round(mean_dmax, 6),
                "std_abs_delta_p": round(float(faith_df["abs_delta_p_drop_max"].std(ddof=1)), 6),
                "median_abs_delta_p": round(float(faith_df["abs_delta_p_drop_max"].median()), 6),
                "decision_flip_rate_pct": round(100.0 * float(faith_df["pred_flip_drop_max"].sum()) / n_f, 2),
                "faithful_gating_verified": bool(mean_dmax > mean_dmin),
            },
            {
                "perturbation": "mask_lowest_weighted_modality (w_min)",
                "n_eligible": n_f,
                "mean_abs_delta_p": round(mean_dmin, 6),
                "std_abs_delta_p": round(float(faith_df["abs_delta_p_drop_min"].std(ddof=1)), 6),
                "median_abs_delta_p": round(float(faith_df["abs_delta_p_drop_min"].median()), 6),
                "decision_flip_rate_pct": round(100.0 * float(faith_df["pred_flip_drop_min"].sum()) / n_f, 2),
                "faithful_gating_verified": bool(mean_dmax > mean_dmin),
            },
        ]
    )
    save_table(faith_summary, xai_dir, "faithfulness_ablation", formats=("csv",))
    save_table(faith_df, xai_dir, "faithfulness_ablation_per_patient", formats=("csv",))

    # Save Calibration & MC Dropout Uncertainty + Reliability Diagram
    cal_r = compute_calibration_metrics(y_all, oof_probs_raw)
    cal_c = compute_calibration_metrics(y_all, oof_probs_cal)
    cal_summary = pd.DataFrame(
        [
            {
                "state": "Uncalibrated (Raw)",
                "ece": round(cal_r["ece"], 4),
                "mce": round(cal_r["mce"], 4),
                "ace": round(cal_r["ace"], 4),
                "brier_score": round(cal_r["brier_score"], 4),
                "nll": round(cal_r["nll"], 4),
                "mc_passes": 20,
                "mean_mc_std": round(float(oof_mc_std.mean()), 4),
                "mean_mutual_info": round(float(oof_mc_mi.mean()), 5),
            },
            {
                "state": "TemperatureScaled (Val-Fit)",
                "ece": round(cal_c["ece"], 4),
                "mce": round(cal_c["mce"], 4),
                "ace": round(cal_c["ace"], 4),
                "brier_score": round(cal_c["brier_score"], 4),
                "nll": round(cal_c["nll"], 4),
                "mc_passes": 20,
                "mean_mc_std": round(float(oof_mc_std.mean()), 4),
                "mean_mutual_info": round(float(oof_mc_mi.mean()), 5),
            },
        ]
    )
    save_table(cal_summary, eval_dir, "calibration_uncertainty_summary", formats=("csv",))

    cr_conf, cr_acc, _ = reliability_curve_bins(y_all, oof_probs_raw, n_bins=8)
    cc_conf, cc_acc, _ = reliability_curve_bins(y_all, oof_probs_cal, n_bins=8)
    fig_rel, ax_rel = plt.subplots(figsize=(5.4, 4.6))
    ax_rel.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")
    ax_rel.plot(cr_conf, cr_acc, marker="o", label=f"Raw (ECE={cal_r['ece']:.3f}, Brier={cal_r['brier_score']:.3f})")
    ax_rel.plot(cc_conf, cc_acc, marker="s", label=f"Temp-Scaled (ECE={cal_c['ece']:.3f}, Brier={cal_c['brier_score']:.3f})")
    ax_rel.set_xlabel("Mean Predicted Probability")
    ax_rel.set_ylabel("Empirical Positive Fraction")
    ax_rel.set_title("Reliability Diagram — Unified 7-Mod OOF (n=122)")
    ax_rel.legend(fontsize=8.5)
    ax_rel.grid(alpha=0.3)
    fig_rel.tight_layout()
    save_figure(fig_rel, eval_dir, "reliability_diagram", dpi=300, formats=("png",))

    # 3-Tier Clinical Triage Assignment across all 122 patients
    max_conf = np.maximum(oof_probs_cal, 1.0 - oof_probs_cal)
    tier = np.where(
        (max_conf >= 0.65) & (oof_mc_std <= 0.08),
        "Tier1_AutoReport",
        np.where((max_conf < 0.56) | (oof_mc_std > 0.14), "Tier3_EscalateUncertain", "Tier2_StandardReview"),
    )
    triage_rows: List[Dict[str, Any]] = []
    for t_lbl in ("Tier1_AutoReport", "Tier2_StandardReview", "Tier3_EscalateUncertain"):
        idx_t = tier == t_lbl
        cnt = int(np.sum(idx_t))
        acc_t = float(np.mean((oof_probs_cal[idx_t] >= 0.5).astype(int) == y_all[idx_t])) if cnt > 0 else 0.0
        triage_rows.append(
            {
                "triage_tier": t_lbl,
                "patient_count": cnt,
                "pct_of_cohort": round(100.0 * cnt / n_tot, 2),
                "calibrated_accuracy": round(acc_t, 4),
                "mean_mc_std": round(float(np.mean(oof_mc_std[idx_t])) if cnt > 0 else 0.0, 4),
                "mean_entropy": round(float(np.mean(oof_mc_ent[idx_t])) if cnt > 0 else 0.0, 4),
            }
        )
    save_table(pd.DataFrame(triage_rows), eval_dir, "clinical_triage_summary", formats=("csv",))

    print("PHASE 5 XAI, FAITHFULNESS, CALIBRATION & TRIAGE COMPLETED")
    print(f"Faithfulness Verified (|ΔP| w_max > w_min): {mean_dmax:.6f} > {mean_dmin:.6f} ({mean_dmax > mean_dmin})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
