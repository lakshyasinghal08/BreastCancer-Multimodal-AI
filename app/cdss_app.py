"""Step 11 Clinical Decision Support System (CDSS) — Clean SaaS Streamlit Application.

Wired directly to ``outputs/final_experiments/multimodal/final_proposed_7mod.pt`` and real
detached modality experts under ``outputs/final_experiments/unimodal/``.

Launch via: ``streamlit run app/cdss_app.py``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.calibration import TemperatureScaler
from src.evaluation import apply_ultrasound_noise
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
    EHRExpertMLP,
    GenomicMicroarrayEncoder,
    HistopathologyClassifier,
    MRIClassifier,
    MammographyClassifier,
    TCGAEHREncoder,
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
from src.utils.paths import resolve_project_path

MODALITY_ORDER_7: Tuple[str, ...] = (
    "mammography",
    "ultrasound",
    "histopathology",
    "mri",
    "clinical",
    "ehr",
    "genomic",
)
MODALITY_LABELS_7: Tuple[str, ...] = (
    "Mammography (CBIS-DDSM)",
    "Ultrasound (BUSI)",
    "Histopathology (IDC / TCGA SVS)",
    "Breast MRI (TCGA)",
    "Clinical Biomarkers (WBCD-30)",
    "EHR Clinical Record (BRCA-33)",
    "Genomic RNA_CNV (TCGA PCA-16)",
)
TCGA_MODALITIES: Tuple[str, ...] = ("histopathology", "mri", "ehr", "rna_cnv")


st.set_page_config(
    page_title="OncoFusion CDSS — Multimodal Breast Cancer AI",
    page_icon=":hospital:",
    layout="wide",
)

# High-contrast clinical SaaS CSS (WCAG AA compliant contrast on clean light surface)
st.markdown(
    """
<style>
.triage-badge {
    padding: 0.75rem 1.0rem;
    border-radius: 0.5rem;
    font-weight: 600;
    font-size: 1.02rem;
    margin: 0.5rem 0 1.0rem 0;
    border: 2px solid;
}
.tier-1 { background-color: #E8F5E9; color: #1B5E20; border-color: #2E7D32; }
.tier-2 { background-color: #FFF8E1; color: #795548; border-color: #F9A825; }
.tier-3 { background-color: #FFEBEE; color: #B71C1C; border-color: #C62828; }
.disclaimer-box {
    background-color: #F1F5F9;
    color: #0F172A;
    border-left: 5px solid #0284C7;
    padding: 0.75rem 1rem;
    border-radius: 0.25rem;
    margin-bottom: 1rem;
}
</style>
""",
    unsafe_allow_html=True,
)


class _LoadedTCGAModel(nn.Module):
    """Runtime inference wrapper supporting Unified7ModalityFusionNet and 4-mod legacy checkpoints."""

    def __init__(self, payload: Dict[str, Any]) -> None:
        super().__init__()
        self.is_7mod = str(payload.get("arch", "")) == "proposed_7mod"
        ehr_dim = int(payload["ehr_in_features"])
        rna_dim = int(payload["rna_in_features"])
        if self.is_7mod:
            self.net_7mod = Unified7ModalityFusionNet(
                d_embed=128,
                attn_dim=64,
                dropout=0.25,
                modality_dropout_prob=0.25,
                ehr_in_features=ehr_dim,
                rna_in_features=rna_dim,
            )
            self.net_7mod.load_state_dict(payload["model_state_dict"], strict=True)
        else:
            self.modalities = tuple(payload["modalities"])
            self.ehr_encoder = TCGAEHREncoder(in_features=ehr_dim, d_embed=128, dropout=0.15)
            self.rna_encoder = GenomicMicroarrayEncoder(in_features=rna_dim, d_embed=128, dropout=0.2)
            self.fusion_head = BreastCancerMultimodalFusionNetwork(
                d_embed=128,
                num_heads=4,
                num_layers=2,
                d_ff=256,
                num_classes=2,
                num_subtypes=6,
                dropout=0.25,
                load_pretrained_experts=False,
                num_modalities=4,
                modality_dropout_prob=0.25,
                include_expert_manager=False,
            )
            self.load_state_dict(payload["model_state_dict"], strict=True)
        self.temperature = float(payload.get("temperature", 1.0))

    def forward(self, inputs_by_mod: Dict[str, torch.Tensor], modality_mask: torch.Tensor) -> Dict[str, Any]:
        if self.is_7mod:
            b = modality_mask.shape[0]
            tok7 = torch.zeros((b, 7, 128), device=modality_mask.device, dtype=torch.float32)
            tok7[:, 2, :] = inputs_by_mod["histopathology"]
            tok7[:, 3, :] = inputs_by_mod["mri"]
            mask7 = torch.zeros((b, 7), device=modality_mask.device, dtype=torch.bool)
            mask7[:, 2] = modality_mask[:, 0]
            mask7[:, 3] = modality_mask[:, 1]
            mask7[:, 5] = modality_mask[:, 2]
            mask7[:, 6] = modality_mask[:, 3]
            out = self.net_7mod(
                tok7,
                mask7,
                task_type="t_stage",
                raw_ehr=inputs_by_mod["ehr"],
                raw_rna=inputs_by_mod["rna_cnv"],
            )
            out["confidence_weights"] = out["confidence_weights"][:, [2, 3, 5, 6]]
            return out

        toks = torch.stack(
            [
                inputs_by_mod["histopathology"],
                inputs_by_mod["mri"],
                self.ehr_encoder(inputs_by_mod["ehr"]),
                self.rna_encoder(inputs_by_mod["rna_cnv"]),
            ],
            dim=1,
        )
        return self.fusion_head.forward_from_latent(toks, modality_mask)


@st.cache_resource
def _load_config_and_manifest() -> Tuple[Dict[str, Any], pd.DataFrame]:
    cfg = load_config()
    man = pd.read_parquet(resolve_project_path("outputs/tables/curated_master_manifest.parquet"))
    return cfg, man


@st.cache_resource
def _load_vision_experts() -> Dict[str, nn.Module]:
    uni_dir = resolve_project_path("outputs/final_experiments/unimodal")
    specs: List[Tuple[str, str, nn.Module]] = [
        ("mammography", "mammography", MammographyClassifier(in_channels=1, d_embed=128)),
        ("ultrasound", "ultrasound", UltrasoundClassifier(in_channels=1, d_embed=128)),
        ("histopathology", "histopathology_idc", HistopathologyClassifier(in_channels=3, d_embed=128)),
        ("mri", "mri", MRIClassifier(in_channels=1, d_embed=128)),
    ]
    loaded: Dict[str, nn.Module] = {}
    for mod_key, folder_name, net in specs:
        sd = torch.load(uni_dir / folder_name / "best_model.pt", map_location="cpu", weights_only=False)
        net.load_state_dict(sd.get("model_state_dict", sd), strict=True)
        net.eval()
        loaded[mod_key] = net
    return loaded


@st.cache_resource
def _load_final_7mod_model() -> Tuple[Unified7ModalityFusionNet, Dict[str, Any]]:
    ckpt = resolve_project_path("outputs/final_experiments/multimodal/final_proposed_7mod.pt")
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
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


@st.cache_data
def _load_tcga_runtime_bundle() -> Dict[str, Any]:
    exp_dir = resolve_project_path("outputs/final_experiments")
    tcga_splits = pd.read_parquet(resolve_project_path("outputs/splits/tcga_paired_multimodal_splits.parquet")).sort_values("patient_id").reset_index(drop=True)
    prop_cfg = json.loads((exp_dir / "multimodal" / "final_proposed_config.json").read_text(encoding="utf-8"))
    vis = np.load(resolve_project_path("outputs/cache/tcga_vision_tokens_cap16.npz"), allow_pickle=False)
    vis_pids = [str(p) for p in vis["patient_ids"]]
    pid_to_vis = {p: i for i, p in enumerate(vis_pids)}

    demo = pd.read_csv(resolve_project_path("datasets/Vision_Genomic_Fusion/Clinical_Demographic_Data.csv"), usecols=["Patient_ID", "diagnoses_ajcc_pathologic_t"])
    demo["Patient_ID"] = demo["Patient_ID"].astype(str).str.strip()
    t_map = {
        str(r["Patient_ID"]): (0 if ("T1" in str(r["diagnoses_ajcc_pathologic_t"]) and "T2" not in str(r["diagnoses_ajcc_pathologic_t"]) and "T3" not in str(r["diagnoses_ajcc_pathologic_t"]) and "T4" not in str(r["diagnoses_ajcc_pathologic_t"])) else 1)
        for _, r in demo.iterrows()
    }

    rna_raw = pd.read_csv(resolve_project_path("datasets/Vision_Genomic_Fusion/RNA_CNV_ModelReady.csv"))
    rna_raw["Patient_ID"] = rna_raw["Patient_ID"].astype(str).str.strip()
    rna_cols = [c for c in rna_raw.columns if c != "Patient_ID"]

    ehr_raw = load_ehr_brca_dataframe(resolve_project_path("datasets/EHR/BRCA.csv"), drop_missing_targets=False, deduplicate=True)
    ehr_raw["Patient_ID"] = ehr_raw["Patient_ID"].astype(str).str.strip()
    ehr_num_cols = ["Age", "Protein1", "Protein2", "Protein3", "Protein4"]
    ehr_cat_cols = ["Gender", "Tumour_Stage", "Histology", "ER status", "PR status", "HER2 status", "Surgery_type"]
    ehr_cols = [c for c in ehr_num_cols + ehr_cat_cols if c in ehr_raw.columns]

    return {
        "tcga_splits": tcga_splits,
        "t_map": t_map,
        "prop_cfg": prop_cfg,
        "svs_emb": vis["histopathology"].astype(np.float32),
        "mri_emb": vis["mri"].astype(np.float32),
        "has_svs": vis["has_histopathology"].astype(bool),
        "has_mri": vis["has_mri"].astype(bool),
        "ehr_pids": set(ehr_raw[ehr_raw["Age"].notna()]["Patient_ID"].tolist()),
        "pid_to_vis": pid_to_vis,
        "rna_raw": rna_raw,
        "rna_cols": rna_cols,
        "ehr_raw": ehr_raw,
        "ehr_num_cols": ehr_num_cols,
        "ehr_cat_cols": ehr_cat_cols,
        "ehr_cols": ehr_cols,
    }


def _triage_badge(prob_cal: float, mc_std: float) -> Tuple[str, str]:
    max_conf = max(prob_cal, 1.0 - prob_cal)
    if max_conf >= 0.65 and mc_std <= 0.08:
        return "Tier 1 — AutoReport (High Confidence)", "tier-1"
    if max_conf < 0.56 or mc_std > 0.14:
        return "Tier 3 — EscalateUncertain (Specialist / MDT Review)", "tier-3"
    return "Tier 2 — StandardReview (Moderate Confidence)", "tier-2"


def _render_weight_chart(names: Tuple[str, ...], mask_flags: List[bool], weights: np.ndarray) -> None:
    df_w = pd.DataFrame(
        {
            "Modality": list(names),
            "Active (M_k)": ["Present (1)" if m else "Missing (0)" for m in mask_flags],
            "Gate Weight (w_k)": [round(float(w), 4) for w in weights],
        }
    )
    st.bar_chart(df_w.set_index("Modality")["Gate Weight (w_k)"])
    st.dataframe(df_w, use_container_width=True, hide_index=True)


def _render_upload_cdss(cfg: Dict[str, Any], manifest_df: pd.DataFrame) -> None:
    st.subheader("Interactive Any-Subset Multimodal Inference (final_proposed_7mod.pt)")
    st.caption("Upload any combination of diagnostic scans or tabular CSV inputs to evaluate real-time gating, calibration, Grad-CAM, and SHAP.")

    model_7mod, payload_7mod = _load_final_7mod_model()
    vis_experts = _load_vision_experts()
    exp_dir = resolve_project_path("outputs/final_experiments")

    task_choice = st.radio(
        "Clinical Task Head (Decoupled to Prevent Dataset-Origin Shortcuts)",
        options=["diagnosis", "t_stage", "survival"],
        format_func=lambda t: {
            "diagnosis": "Head A — Lesion Malignancy Diagnosis (Benign vs Malignant)",
            "t_stage": "Head B — Pathologic T-Stage (T1 vs T2+)",
            "survival": "Head C — Patient Survival Risk (Alive vs Dead)",
        }[t],
        horizontal=True,
    )

    col_img, col_tab = st.columns(2)
    uploaded_imgs: Dict[str, Any] = {}
    with col_img:
        st.markdown("##### 1. Radiology & Pathology Scans (Any Subset)")
        for mod_key, lbl in (
            ("mammography", "Mammography Scan (PNG/JPG)"),
            ("ultrasound", "Breast Ultrasound Scan (PNG/JPG)"),
            ("histopathology", "Histopathology H&E Patch (PNG/JPG)"),
            ("mri", "Breast MRI Slice (PNG/JPG)"),
        ):
            uploaded_imgs[mod_key] = st.file_uploader(lbl, type=["png", "jpg", "jpeg"], key=f"up_{mod_key}")

    with col_tab:
        st.markdown("##### 2. Clinical & Molecular Tabular Inputs (Optional CSVs)")
        up_clin_csv = st.file_uploader("Clinical WBCD CSV (30 features, single row)", type=["csv"], key="up_clin")
        up_ehr_csv = st.file_uploader("EHR BRCA CSV row (single row)", type=["csv"], key="up_ehr")
        use_sample_demo = st.checkbox(
            "Pre-populate empty slots with a real held-out test ultrasound scan if no files are uploaded yet",
            value=True,
        )

    tokens_7 = torch.zeros((1, 7, 128), dtype=torch.float32)
    mask_flags = [False] * 7
    gradcam_targets: List[Tuple[str, nn.Module, torch.Tensor]] = []
    shap_clinical_df: Optional[pd.DataFrame] = None

    tmp_dir = resolve_project_path("outputs/cache")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Extract real embeddings for any uploaded imaging modality
    for slot_idx, mod_key in ((0, "mammography"), (1, "ultrasound"), (2, "histopathology"), (3, "mri")):
        up_file = uploaded_imgs[mod_key]
        if up_file is not None:
            tmp_p = tmp_dir / f"cdss_up_{mod_key}.png"
            Image.open(up_file).save(tmp_p)
            img_t = preprocess_modality_image(tmp_p, modality=mod_key, config=cfg, augment=False).unsqueeze(0)
            net = vis_experts[mod_key]
            with torch.no_grad():
                z = net.extract_features(img_t)  # type: ignore[operator]
            tokens_7[0, slot_idx] = z[0]
            mask_flags[slot_idx] = True
            gradcam_targets.append((mod_key, net, img_t))

    # Clinical WBCD CSV (30 numeric features)
    clin_df, clin_cols = load_clinical_wbcd_dataframe(resolve_project_path("datasets/Clinical/data.csv"))
    clin_df["patient_id"] = clin_df["id"].apply(lambda x: f"CLIN_{str(x).strip()}")
    clin_tr_pids = set(manifest_df[(manifest_df["modality"] == "clinical") & (manifest_df["split"] == "train")]["patient_id"])
    c_enc = TabularFeatureEncoder("wbcd_cdss", numeric_cols=clin_cols).fit(clin_df[clin_df["patient_id"].isin(clin_tr_pids)][clin_cols])
    if up_clin_csv is not None:
        df_c_up = pd.read_csv(up_clin_csv)
        x_c = torch.from_numpy(c_enc.transform(df_c_up[clin_cols].iloc[:1]))
        clin_net = ClinicalDiagnosticMLP(in_features=30, d_embed=128)
        sd_c = torch.load(exp_dir / "unimodal" / "clinical_wbcd" / "best_model.pt", map_location="cpu", weights_only=False)
        clin_net.load_state_dict(sd_c.get("model_state_dict", sd_c), strict=True)
        clin_net.eval()
        with torch.no_grad():
            tokens_7[0, 4] = clin_net.extract_features(x_c)[0]
        mask_flags[4] = True
        x_tr_c = torch.from_numpy(c_enc.transform(clin_df[clin_df["patient_id"].isin(clin_tr_pids)][clin_cols]))
        sv = compute_permutation_shap(
            lambda inp: F.softmax(clin_net(inp)[0], dim=-1)[:, 1], x_c, x_tr_c, n_permutations=20, seed=42
        )[0]
        shap_clinical_df = pd.DataFrame({"Feature": clin_cols, "SHAP Value": sv, "Abs SHAP": np.abs(sv)}).sort_values("Abs SHAP", ascending=False).head(10)

    # EHR CSV (33 features)
    if up_ehr_csv is not None:
        ehr_full = load_ehr_brca_dataframe(resolve_project_path("datasets/EHR/BRCA.csv"), drop_missing_targets=True, deduplicate=True)
        ehr_num_cols = ["Age", "Protein1", "Protein2", "Protein3", "Protein4"]
        ehr_cat_cols = ["Gender", "Tumour_Stage", "Histology", "ER status", "PR status", "HER2 status", "Surgery_type"]
        ehr_cols = [c for c in ehr_num_cols + ehr_cat_cols if c in ehr_full.columns]
        ehr_tr_pids = set(manifest_df[(manifest_df["modality"] == "ehr") & (manifest_df["split"] == "train")]["patient_id"])
        ehr_enc = TabularFeatureEncoder(
            "ehr_cdss",
            numeric_cols=[c for c in ehr_num_cols if c in ehr_cols],
            categorical_cols=[c for c in ehr_cat_cols if c in ehr_cols],
            add_missing_indicators=True,
        ).fit(ehr_full[ehr_full["Patient_ID"].astype(str).isin(ehr_tr_pids)][ehr_cols])
        df_e_up = pd.read_csv(up_ehr_csv)
        x_e = torch.from_numpy(ehr_enc.transform(df_e_up[ehr_cols].iloc[:1].fillna(0.0)))
        ehr_net = EHRExpertMLP(in_features=int(x_e.shape[1]), d_embed=128)
        sd_e = torch.load(exp_dir / "unimodal" / "ehr_brca" / "best_model.pt", map_location="cpu", weights_only=False)
        ehr_net.load_state_dict(sd_e.get("model_state_dict", sd_e), strict=True)
        ehr_net.eval()
        with torch.no_grad():
            tokens_7[0, 5] = ehr_net.extract_features(x_e)[0]
        mask_flags[5] = True

    # Fallback default real test scan if nothing uploaded
    if not any(mask_flags) and use_sample_demo:
        busi_row = manifest_df[
            (manifest_df["modality"] == "ultrasound") & (manifest_df["split"] == "test") & (manifest_df["label"] == 1)
        ].sort_values("sample_id").iloc[0]
        img_t = preprocess_modality_image(resolve_project_path(str(busi_row["file_path"])), modality="ultrasound", config=cfg, augment=False).unsqueeze(0)
        us_net = vis_experts["ultrasound"]
        with torch.no_grad():
            tokens_7[0, 1] = us_net.extract_features(img_t)[0]  # type: ignore[operator]
        mask_flags[1] = True
        gradcam_targets.append((f"ultrasound ({busi_row['patient_id']})", us_net, img_t))

    if not any(mask_flags):
        st.info("Upload at least 1 modality image or CSV above to run multimodal clinical inference.")
        return

    mask_t = torch.tensor([mask_flags], dtype=torch.bool)
    with torch.no_grad():
        out = model_7mod(tokens_7, mask_t, task_type=task_choice)
        logits_np = out["logits"].numpy()
        prob_raw = float(out["probabilities"][0, 1].item())
        weights = out["confidence_weights"][0].numpy()

    scaler = TemperatureScaler(initial_temperature=float(payload_7mod.get("temperature", 1.0)) if task_choice == "t_stage" else 1.0)
    prob_cal = float(scaler.predict_proba(logits_np)[0])

    mc = compute_mc_dropout_uncertainty(
        lambda: F.softmax(model_7mod(tokens_7, mask_t, task_type=task_choice)["logits"], dim=-1)[:, 1].numpy(),
        model=model_7mod,
        n_passes=20,
        seed=42,
    )
    mc_std = float(mc["mc_std"][0])
    tier_text, tier_cls = _triage_badge(prob_cal, mc_std)

    st.markdown(f"<div class='triage-badge {tier_cls}'>3-Tier Clinical Decision Triage: {tier_text}</div>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Calibrated Positive Risk", f"{prob_cal:.3f}", f"Raw: {prob_raw:.3f}")
    c2.metric("MC Dropout Std (M=20)", f"{mc_std:.4f}")
    c3.metric("Active Modalities", f"{sum(mask_flags)} / 7")
    c4.metric("Task Head", task_choice)

    st.markdown("#### Active Modality Attention Weight Breakdown (`w_k = 0.0` strictly when missing)")
    _render_weight_chart(MODALITY_LABELS_7, mask_flags, weights)

    col_gc, col_sh = st.columns(2)
    with col_gc:
        st.markdown("#### Spatial XAI: Live Grad-CAM & Grad-CAM++")
        if gradcam_targets:
            for g_label, g_net, g_img in gradcam_targets:
                tl = find_target_vision_layer(g_net)
                gc = GradCAM(g_net, tl)
                gcpp = GradCAMPlusPlus(g_net, tl)
                try:
                    hm1 = gc.generate(g_img, target_index=1)
                    hm2 = gcpp.generate(g_img, target_index=1)
                finally:
                    gc.close()
                    gcpp.close()
                arr = g_img[0].detach().cpu().numpy()
                disp = np.clip((np.transpose(arr, (1, 2, 0)) * 0.5 + 0.5) if arr.shape[0] == 3 else (arr[0] * 0.5 + 0.5), 0.0, 1.0)
                cmap_b = None if arr.shape[0] == 3 else "gray"
                fig, axes = plt.subplots(1, 3, figsize=(8.5, 2.8))
                axes[0].imshow(disp, cmap=cmap_b)
                axes[0].set_title(g_label)
                axes[1].imshow(disp, cmap=cmap_b)
                axes[1].imshow(hm1, cmap="jet", alpha=0.45)
                axes[1].set_title("Grad-CAM")
                axes[2].imshow(disp, cmap=cmap_b)
                axes[2].imshow(hm2, cmap="jet", alpha=0.45)
                axes[2].set_title("Grad-CAM++")
                for a in axes:
                    a.axis("off")
                fig.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
        else:
            st.caption("Upload an imaging scan to view live Grad-CAM / Grad-CAM++ overlays.")

    with col_sh:
        st.markdown("#### Tabular XAI: SHAP Top-Feature Attributions")
        if shap_clinical_df is not None:
            fig_s, ax_s = plt.subplots(figsize=(6.0, 3.6))
            top_rev = shap_clinical_df.iloc[::-1]
            ax_s.barh(top_rev["Feature"], top_rev["SHAP Value"], color=["#C62828" if v > 0 else "#1565C0" for v in top_rev["SHAP Value"]])
            ax_s.set_title("Live Instance SHAP (WBCD Top 10)")
            ax_s.set_xlabel("Shapley Value")
            fig_s.tight_layout()
            st.pyplot(fig_s)
            plt.close(fig_s)
        else:
            st.image(str(exp_dir / "evaluation" / "xai" / "shap_clinical_wbcd.png"), caption="Global WBCD Clinical SHAP Top-10")
            st.image(str(exp_dir / "evaluation" / "xai" / "shap_tcga_ehr.png"), caption="Global TCGA EHR SHAP Top-10")


def _build_patient_fold_inputs(patient_id: str, fold_idx: int, bundle: Dict[str, Any], payload: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    fold_pt = resolve_project_path(f"outputs/final_experiments/phase2_embeddings/tcga_fold_{fold_idx}_embeddings.pt")
    d = torch.load(fold_pt, map_location="cpu", weights_only=False)
    idx = d["patient_id"].index(patient_id)
    rna_tensor = d["rna_pca16_vec"] if str(payload.get("rna_representation", "pca_16")) == "pca_16" else d["rna_raw331_vec"]
    return {
        "histopathology": d["svs_embed"][idx : idx + 1].float(),
        "mri": d["mri_embed"][idx : idx + 1].float(),
        "ehr": d["ehr_vec"][idx : idx + 1].float(),
        "rna_cnv": rna_tensor[idx : idx + 1].float(),
    }


def _render_tcga_patient_explorer(bundle: Dict[str, Any]) -> None:
    st.subheader("TCGA-BRCA Paired Cohort Explorer (Out-of-Fold Evaluation & Missing-Modality Simulation)")
    splits_df = bundle["tcga_splits"]
    patient_list = splits_df["patient_id"].astype(str).tolist()
    sel_pid = st.selectbox("Select Real TCGA-BRCA Patient ID", patient_list, index=0)
    row = splits_df[splits_df["patient_id"] == sel_pid].iloc[0]
    fold_idx = int(row["fold"])
    v_idx = bundle["pid_to_vis"][sel_pid]

    has_svs_real = bool(bundle["has_svs"][v_idx])
    has_mri_real = bool(bundle["has_mri"][v_idx])
    has_ehr_real = sel_pid in bundle["ehr_pids"]
    has_rna_real = True

    c_left, c_right = st.columns([1.2, 1.0])
    with c_left:
        st.write(
            {
                "Patient ID": sel_pid,
                "Held-Out CV Fold": fold_idx,
                "Ground Truth Pathologic T-Stage": "T2+ (1)" if bundle["t_map"][sel_pid] == 1 else "T1 (0)",
                "Histopathology (SVS)": has_svs_real,
                "Breast MRI": has_mri_real,
                "EHR (BRCA.csv)": has_ehr_real,
                "RNA_CNV (PCA-16)": has_rna_real,
            }
        )
    with c_right:
        use_svs = st.checkbox("Histopathology (SVS)", value=has_svs_real, disabled=not has_svs_real, key="tcga_svs")
        use_mri = st.checkbox("Breast MRI", value=has_mri_real, disabled=not has_mri_real, key="tcga_mri")
        use_ehr = st.checkbox("EHR Clinical Record", value=has_ehr_real, disabled=not has_ehr_real, key="tcga_ehr")
        use_rna = st.checkbox("RNA_CNV (PCA-16)", value=has_rna_real, disabled=not has_rna_real, key="tcga_rna")

    mask_flags = [use_svs, use_mri, use_ehr, use_rna]
    if not any(mask_flags):
        st.error("At least 1 active modality is required.")
        return

    ckpt_path = resolve_project_path(f"outputs/final_experiments/multimodal/proposed_folds/fold_{fold_idx}_model.pt")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = _LoadedTCGAModel(payload)
    model.eval()

    inputs_by_mod = _build_patient_fold_inputs(sel_pid, fold_idx, bundle, payload)
    mask_t = torch.tensor([mask_flags], dtype=torch.bool)
    with torch.no_grad():
        out = model(inputs_by_mod, mask_t)
        logits_np = out["logits"].numpy()
        prob_raw = float(F.softmax(out["logits"], dim=-1)[0, 1].item())
        weights = out["confidence_weights"][0].numpy()

    prob_cal = float(TemperatureScaler(initial_temperature=model.temperature).predict_proba(logits_np)[0])
    mc = compute_mc_dropout_uncertainty(
        lambda: F.softmax(model(inputs_by_mod, mask_t)["logits"], dim=-1)[:, 1].numpy(),
        model=model,
        n_passes=20,
        seed=42,
    )
    mc_std = float(mc["mc_std"][0])
    tier_text, tier_cls = _triage_badge(prob_cal, mc_std)

    st.markdown(f"<div class='triage-badge {tier_cls}'>3-Tier Clinical Decision Triage: {tier_text}</div>", unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Calibrated T2+ Risk", f"{prob_cal:.3f}", f"Raw: {prob_raw:.3f}")
    m2.metric("MC Dropout Std (M=20)", f"{mc_std:.4f}")
    m3.metric("Predictive Entropy", f"{float(mc['predictive_entropy'][0]):.4f}")

    _render_weight_chart(TCGA_MODALITIES, mask_flags, weights)


def _render_noise_sandbox(cfg: Dict[str, Any], manifest_df: pd.DataFrame) -> None:
    st.subheader("Ultrasound Noise Robustness & Live Grad-CAM++ Inspector (BUSI)")
    vis_experts = _load_vision_experts()
    net = vis_experts["ultrasound"]
    sub = manifest_df[
        (manifest_df["modality"].astype(str).str.lower() == "ultrasound")
        & (manifest_df["split"].astype(str).str.lower() == "test")
    ].sort_values("sample_id").reset_index(drop=True)

    c1, c2 = st.columns(2)
    with c1:
        sel_sample = st.selectbox("BUSI Held-Out Test Scan", sub["sample_id"].astype(str).tolist(), key="busi_sel")
    with c2:
        n_type = st.selectbox("Noise Perturbation", ["none", "gaussian", "salt_pepper", "speckle"], key="busi_nt")
        n_lvl = st.slider("Severity", 0.0, 0.35, 0.0, 0.02, key="busi_nl")

    rec = sub[sub["sample_id"] == sel_sample].iloc[0]
    img_t = preprocess_modality_image(resolve_project_path(str(rec["file_path"])), modality="ultrasound", config=cfg, augment=False).unsqueeze(0)
    if n_type != "none" and n_lvl > 0.0:
        img_t = apply_ultrasound_noise(img_t, noise_type=n_type, level=n_lvl, seed=42)

    with torch.no_grad():
        prob = float(F.softmax(net(img_t)[0], dim=-1)[0, 1].item())
    tl = find_target_vision_layer(net)
    gc = GradCAM(net, tl)
    gcpp = GradCAMPlusPlus(net, tl)
    try:
        hm1 = gc.generate(img_t, target_index=1)
        hm2 = gcpp.generate(img_t, target_index=1)
    finally:
        gc.close()
        gcpp.close()

    k1, k2 = st.columns(2)
    k1.metric("Predicted Malignancy Prob", f"{prob:.4f}")
    k2.metric("Ground Truth", "Malignant (1)" if int(rec["label"]) == 1 else "Benign (0)")

    disp = np.clip(img_t[0, 0].detach().cpu().numpy() * 0.5 + 0.5, 0.0, 1.0)
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.2))
    axes[0].imshow(disp, cmap="gray")
    axes[0].set_title("Ultrasound Input")
    axes[1].imshow(disp, cmap="gray")
    axes[1].imshow(hm1, cmap="jet", alpha=0.45)
    axes[1].set_title("Grad-CAM")
    axes[2].imshow(disp, cmap="gray")
    axes[2].imshow(hm2, cmap="jet", alpha=0.45)
    axes[2].set_title("Grad-CAM++")
    for a in axes:
        a.axis("off")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def _render_audit_dashboard() -> None:
    st.subheader("Verified Benchmarks, XAI Faithfulness, Calibration & Profiling Audit")
    exp_dir = resolve_project_path("outputs/final_experiments")
    st.markdown("#### Master Results Table (`outputs/final_experiments/master_results_table.csv`)")
    st.dataframe(pd.read_csv(exp_dir / "master_results_table.csv"), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Objective 3: XAI Faithfulness (`|ΔP|` `w_max` vs `w_min`)")
        st.dataframe(pd.read_csv(exp_dir / "evaluation" / "xai" / "faithfulness_ablation.csv"), use_container_width=True, hide_index=True)
        st.markdown("#### Objective 5: Calibration & 3-Tier Triage")
        st.dataframe(pd.read_csv(exp_dir / "evaluation" / "calibration_uncertainty_summary.csv"), use_container_width=True, hide_index=True)
        st.dataframe(pd.read_csv(exp_dir / "evaluation" / "clinical_triage_summary.csv"), use_container_width=True, hide_index=True)
    with c2:
        st.markdown("#### Objective 4: Detached Efficiency Profiling")
        st.dataframe(pd.read_csv(exp_dir / "evaluation" / "efficiency_profiling.csv"), use_container_width=True, hide_index=True)
        st.image(str(exp_dir / "evaluation" / "reliability_diagram.png"), caption="Reliability Diagram (Raw vs Temp-Scaled)")

    st.markdown("#### Objective 1: DeLong, McNemar & 95% Bootstrap CIs")
    st.dataframe(pd.read_csv(exp_dir / "evaluation" / "statistical_validation.csv"), use_container_width=True, hide_index=True)


def main() -> None:
    st.title("OncoFusion CDSS — Missing-Modality-Resilient Breast Cancer AI")
    st.markdown(
        "<div class='disclaimer-box'><strong>Clinical Safety Notice:</strong> Research decision-support prototype only — "
        "not a replacement for certified radiologists or pathologists. Predictions reflect verified checkpoints saved in "
        "<code>outputs/final_experiments/multimodal/final_proposed_7mod.pt</code>.</div>",
        unsafe_allow_html=True,
    )
    cfg, manifest_df = _load_config_and_manifest()
    bundle = _load_tcga_runtime_bundle()

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Upload Any Subset (7-Mod CDSS)",
            "2. TCGA-BRCA Out-of-Fold Triage",
            "3. Ultrasound Noise & Grad-CAM++",
            "4. Benchmarks, Faithfulness & Profiling",
        ]
    )
    with tab1:
        _render_upload_cdss(cfg, manifest_df)
    with tab2:
        _render_tcga_patient_explorer(bundle)
    with tab3:
        _render_noise_sandbox(cfg, manifest_df)
    with tab4:
        _render_audit_dashboard()


if __name__ == "__main__":
    main()
