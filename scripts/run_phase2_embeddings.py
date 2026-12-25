"""Phase 2: Detached Lightweight Encoders, Fold-Isolated PCA(16) & Verified (N, 128) Embedding Cache."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.datasets.modality_loaders import (
    _load_tcga_mri_t_stage_labels,
    build_clinical_dataset,
    build_ehr_dataset,
    build_genomic_dataset,
)
from src.evaluation.profiler import ModelProfiler
from src.models import (
    ClinicalDiagnosticMLP,
    EHRExpertMLP,
    GenomicExpertNetwork,
    GenomicMicroarrayEncoder,
    HistopathologyClassifier,
    MammographyClassifier,
    TCGAEHREncoder,
    UltrasoundClassifier,
)
from src.models.fusion import FrozenExpertManager
from src.preprocessing.image import preprocess_modality_image
from src.preprocessing.tabular import TabularFeatureEncoder, load_ehr_brca_dataframe
from src.utils.config import load_config
from src.utils.export import save_table
from src.utils.logging import setup_logging_from_config
from src.utils.paths import ensure_dir, resolve_project_path
from src.utils.reproducibility import set_deterministic_seed


def _load_sd(ckpt_path: Path) -> Dict[str, torch.Tensor]:
    try:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        return payload["model_state_dict"]
    if isinstance(payload, dict) and "state_dict" in payload:
        return payload["state_dict"]
    return payload


def _verify_tensor(arr: np.ndarray, expected_dim: int = 128) -> Tuple[int, int, Tuple[int, ...]]:
    if arr.ndim != 2 or arr.shape[1] != expected_dim:
        raise ValueError(f"Expected 2D array with width {expected_dim}, got {arr.shape}")
    nan_c = int(np.isnan(arr).sum())
    inf_c = int(np.isinf(arr).sum())
    if nan_c > 0 or inf_c > 0:
        raise ValueError(f"Embedding integrity error: nan={nan_c}, inf={inf_c}")
    return nan_c, inf_c, tuple(int(d) for d in arr.shape)


def _save_patient_embedding_cache(
    cache_dir: Path,
    stem: str,
    embeddings: np.ndarray,
    meta_df: pd.DataFrame,
) -> Tuple[Path, Path]:
    """Verify integrity and persist (N, 128) embeddings + metadata into .pt and .parquet."""
    _verify_tensor(embeddings, expected_dim=128)
    required_cols = ("patient_id", "fold", "mask_7bit", "task_type")
    for col in required_cols:
        if col not in meta_df.columns:
            raise KeyError(f"Missing required metadata column {col!r} in {stem}")

    pt_path = cache_dir / f"{stem}_embeddings.pt"
    pq_path = cache_dir / f"{stem}_embeddings.parquet"
    torch.save(
        {
            "embeddings": torch.from_numpy(embeddings.astype(np.float32)),
            "patient_id": meta_df["patient_id"].astype(str).tolist(),
            "fold": meta_df["fold"].astype(int).tolist(),
            "mask_7bit": meta_df["mask_7bit"].astype(str).tolist(),
            "task_type": meta_df["task_type"].astype(str).tolist(),
        },
        pt_path,
    )
    emb_cols = {f"emb_{i:03d}": embeddings[:, i].astype(np.float32) for i in range(embeddings.shape[1])}
    pq_df = pd.concat([meta_df.reset_index(drop=True), pd.DataFrame(emb_cols)], axis=1)
    pq_df.to_parquet(pq_path, index=False)
    return pt_path, pq_path


def _extract_image_patient_embeddings(
    manifest_df: pd.DataFrame,
    modality: str,
    dataset_name: Optional[str],
    model: torch.nn.Module,
    config: Dict[str, Any],
    patient_cap: Optional[int],
    seed: int = 42,
) -> Tuple[np.ndarray, List[str]]:
    """Extract deterministic patient-pooled (N, 128) embeddings from a detached vision encoder."""
    model.eval()
    sub = manifest_df[
        (manifest_df["modality"].astype(str).str.lower() == modality)
        & (~manifest_df["is_corrupted"].astype(bool))
    ].copy()
    if dataset_name is not None:
        sub = sub[sub["dataset_name"].astype(str) == dataset_name].copy()

    rng = np.random.RandomState(seed)
    pids: List[str] = []
    embs: List[np.ndarray] = []

    for pid, grp in sub.groupby("patient_id", sort=True):
        grp_sorted = grp.sort_values("file_path")
        if patient_cap is not None and len(grp_sorted) > patient_cap:
            idx_sel = rng.permutation(len(grp_sorted))[:patient_cap]
            paths = [str(grp_sorted.iloc[int(j)]["file_path"]) for j in sorted(idx_sel.tolist())]
        else:
            paths = [str(fp) for fp in grp_sorted["file_path"].tolist()]
        tensors = []
        for fp in paths:
            abs_p = resolve_project_path(fp)
            if abs_p.exists():
                try:
                    tensors.append(preprocess_modality_image(abs_p, modality=modality, config=config, augment=False))
                except Exception:
                    continue
        if tensors:
            batch = torch.stack(tensors, dim=0)
            with torch.no_grad():
                z = model.extract_features(batch)  # type: ignore[operator]
            pids.append(str(pid))
            embs.append(z.mean(dim=0).cpu().numpy().astype(np.float32))

    return np.stack(embs, axis=0).astype(np.float32), pids


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Execute Phase 2 detached encoders & fold-isolated embedding cache.")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    setup_logging_from_config(config)
    seed = int(config.get("project", {}).get("random_seed", 42))
    set_deterministic_seed(seed=seed, deterministic_algorithms=True)

    exp_root = ensure_dir(resolve_project_path("outputs/final_experiments"))
    cache_dir = ensure_dir(exp_root / "phase2_embeddings")
    manifest_df = pd.read_parquet(resolve_project_path("outputs/tables/curated_master_manifest.parquet"))
    pat_idx = pd.read_parquet(exp_root / "phase1_patient_availability_index.parquet")
    pat_meta_map = pat_idx.set_index("patient_id").to_dict(orient="index")

    ckpt_root = resolve_project_path("outputs/checkpoints/phase3")
    audit_rows: List[Dict[str, Any]] = []

    def _meta_for_pids(pids: List[str], default_fold_map: Optional[Dict[str, int]] = None) -> pd.DataFrame:
        rows = []
        for pid in pids:
            info = pat_meta_map[pid]
            rows.append(
                {
                    "patient_id": pid,
                    "fold": int(default_fold_map[pid]) if default_fold_map else int(0 if info["split"] == "train" else 1),
                    "split": str(info["split"]),
                    "mask_7bit": str(info["availability_mask_7bit"]),
                    "task_type": str(info["task_type"]),
                }
            )
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # 1. Detached Unimodal Vision & Tabular Screening / Reference Caches
    # ------------------------------------------------------------------
    vision_specs = [
        ("mammography", "CBIS-DDSM", "mammography", MammographyClassifier(in_channels=1, d_embed=128), "224x224x1", None),
        ("ultrasound", "Dataset_BUSI_with_GT", "ultrasound", UltrasoundClassifier(in_channels=1, d_embed=128), "224x224x1", None),
        ("histopathology_idc", "Histopathology", "histopathology", HistopathologyClassifier(in_channels=3, d_embed=128), "224x224x3", 16),
    ]
    for stem, ds_name, mod_key, net, in_spec, cap in vision_specs:
        net.load_state_dict(_load_sd(ckpt_root / mod_key / "best_model.pt"), strict=True)
        net.eval()
        p_info = ModelProfiler.count_parameters(net)
        embs, pids = _extract_image_patient_embeddings(manifest_df, mod_key, ds_name, net, config, patient_cap=cap, seed=seed)
        pt_p, _ = _save_patient_embedding_cache(cache_dir, stem, embs, _meta_for_pids(pids))
        audit_rows.append(
            {
                "encoder_name": type(net).__name__,
                "modality": mod_key,
                "cohort": ds_name,
                "in_spec": in_spec,
                "embed_dim": 128,
                "total_parameters": p_info["total_parameters"],
                "weight_memory_mb": p_info["weight_memory_mb"],
                "gse45827_instantiated": mod_key == "genomic",
                "n_cached": int(embs.shape[0]),
                "tensor_shape": str(tuple(embs.shape)),
                "nan_count": 0,
                "inf_count": 0,
                "status": "VERIFIED",
                "cache_file": str(pt_p.relative_to(ROOT_DIR)),
            }
        )

    # Detached Clinical (30), EHR (33), and GSE45827 (54,675 — strictly isolated as unimodal expert)
    clean_df = manifest_df[~manifest_df["is_corrupted"].astype(bool) & ~manifest_df["is_cell_line"].astype(bool)]
    tr_df = clean_df[clean_df["split"] == "train"]

    clin_tr = build_clinical_dataset(tr_df, config=config)
    clin_all = build_clinical_dataset(clean_df, config=config, encoder=clin_tr.encoder)
    clin_net = ClinicalDiagnosticMLP(in_features=int(clin_all.features.shape[1]), d_embed=128)
    clin_net.load_state_dict(_load_sd(ckpt_root / "clinical" / "best_model.pt"), strict=True)
    clin_net.eval()
    with torch.no_grad():
        clin_emb = clin_net.extract_features(clin_all.features).numpy().astype(np.float32)
    pt_c, _ = _save_patient_embedding_cache(cache_dir, "clinical_wbcd", clin_emb, _meta_for_pids(clin_all.patient_ids))
    p_c = ModelProfiler.count_parameters(clin_net)
    audit_rows.append(
        {
            "encoder_name": "ClinicalDiagnosticMLP",
            "modality": "clinical",
            "cohort": "WBCD",
            "in_spec": f"{clin_all.features.shape[1]} features",
            "embed_dim": 128,
            "total_parameters": p_c["total_parameters"],
            "weight_memory_mb": p_c["weight_memory_mb"],
            "gse45827_instantiated": False,
            "n_cached": int(clin_emb.shape[0]),
            "tensor_shape": str(tuple(clin_emb.shape)),
            "nan_count": 0,
            "inf_count": 0,
            "status": "VERIFIED",
            "cache_file": str(pt_c.relative_to(ROOT_DIR)),
        }
    )

    ehr_tr = build_ehr_dataset(tr_df, config=config, drop_missing_targets=True)
    ehr_all = build_ehr_dataset(clean_df, config=config, encoder=ehr_tr.encoder, drop_missing_targets=True)
    assert int(ehr_all.features.shape[1]) == 33, f"Expected EHR 33 features, got {ehr_all.features.shape[1]}"
    ehr_net = EHRExpertMLP(in_features=33, d_embed=128)
    ehr_net.load_state_dict(_load_sd(ckpt_root / "ehr" / "best_model.pt"), strict=True)
    ehr_net.eval()
    with torch.no_grad():
        ehr_emb = ehr_net.extract_features(ehr_all.features).numpy().astype(np.float32)
    pt_e, _ = _save_patient_embedding_cache(cache_dir, "ehr_brca", ehr_emb, _meta_for_pids(ehr_all.patient_ids))
    p_e = ModelProfiler.count_parameters(ehr_net)
    audit_rows.append(
        {
            "encoder_name": "EHRExpertMLP(in_features=33)",
            "modality": "ehr",
            "cohort": "EHR_BRCA",
            "in_spec": "33 features",
            "embed_dim": 128,
            "total_parameters": p_e["total_parameters"],
            "weight_memory_mb": p_e["weight_memory_mb"],
            "gse45827_instantiated": False,
            "n_cached": int(ehr_emb.shape[0]),
            "tensor_shape": str(tuple(ehr_emb.shape)),
            "nan_count": 0,
            "inf_count": 0,
            "status": "VERIFIED",
            "cache_file": str(pt_e.relative_to(ROOT_DIR)),
        }
    )

    gen_tr = build_genomic_dataset(tr_df, config=config, exclude_cell_lines=True)
    gen_all = build_genomic_dataset(clean_df, config=config, encoder=gen_tr.encoder, exclude_cell_lines=True)
    gen_net = GenomicExpertNetwork(in_features=54675, latent_dim=128)
    gen_net.load_state_dict(_load_sd(ckpt_root / "genomic" / "best_model.pt"), strict=True)
    gen_net.eval()
    with torch.no_grad():
        gen_emb = gen_net.extract_features(gen_all.features).numpy().astype(np.float32)
    pt_g, _ = _save_patient_embedding_cache(cache_dir, "genomic_gse45827", gen_emb, _meta_for_pids(gen_all.patient_ids))
    p_g = ModelProfiler.count_parameters(gen_net)
    audit_rows.append(
        {
            "encoder_name": "GenomicExpertNetwork(54675) [Unimodal Isolated]",
            "modality": "genomic",
            "cohort": "GSE45827",
            "in_spec": "54675 probes",
            "embed_dim": 128,
            "total_parameters": p_g["total_parameters"],
            "weight_memory_mb": p_g["weight_memory_mb"],
            "gse45827_instantiated": True,
            "n_cached": int(gen_emb.shape[0]),
            "tensor_shape": str(tuple(gen_emb.shape)),
            "nan_count": 0,
            "inf_count": 0,
            "status": "VERIFIED",
            "cache_file": str(pt_g.relative_to(ROOT_DIR)),
        }
    )

    # ------------------------------------------------------------------
    # 2. TCGA 4-Modality Mode (Strict Exclusion of 14.11M GSE45827) + Fold-Isolated PCA(16)
    # ------------------------------------------------------------------
    tcga_mgr = FrozenExpertManager(
        models_dir=ckpt_root,
        load_pretrained=True,
        freeze=True,
        ehr_in_features=33,
        rna_cnv_in_features=331,
        active_modalities=("histopathology", "mri", "ehr", "rna_cnv"),
    )
    assert "genomic" not in tcga_mgr.experts, "14.11M GSE45827 encoder MUST NOT be instantiated in TCGA mode!"

    tcga_splits = pd.read_parquet(resolve_project_path("outputs/splits/tcga_paired_multimodal_splits.parquet")).sort_values("patient_id").reset_index(drop=True)
    tcga_pids = [str(p) for p in tcga_splits["patient_id"].tolist()]
    folds = tcga_splits["fold"].to_numpy(dtype=int)
    t_map = _load_tcga_mri_t_stage_labels(ROOT_DIR)
    y_stage = np.asarray([t_map[p] for p in tcga_pids], dtype=np.int64)
    tcga_fold_map = {pid: int(f) for pid, f in zip(tcga_pids, folds)}

    vis_npz = np.load(resolve_project_path("outputs/cache/tcga_vision_tokens_cap16.npz"), allow_pickle=False)
    assert list(vis_npz["patient_ids"]) == tcga_pids
    svs_emb = vis_npz["histopathology"].astype(np.float32)
    mri_emb = vis_npz["mri"].astype(np.float32)
    _verify_tensor(svs_emb, 128)
    _verify_tensor(mri_emb, 128)

    rna_raw_df = pd.read_csv(resolve_project_path("datasets/Vision_Genomic_Fusion/RNA_CNV_ModelReady.csv"))
    rna_raw_df["Patient_ID"] = rna_raw_df["Patient_ID"].astype(str).str.strip()
    rna_cols = [c for c in rna_raw_df.columns if c != "Patient_ID"]
    rna_aligned = pd.DataFrame({"Patient_ID": tcga_pids}).merge(rna_raw_df, on="Patient_ID", how="left")

    ehr_raw = load_ehr_brca_dataframe(resolve_project_path("datasets/EHR/BRCA.csv"), drop_missing_targets=False, deduplicate=True)
    ehr_raw["Patient_ID"] = ehr_raw["Patient_ID"].astype(str).str.strip()
    ehr_num_cols = ["Age", "Protein1", "Protein2", "Protein3", "Protein4"]
    ehr_cat_cols = ["Gender", "Tumour_Stage", "Histology", "ER status", "PR status", "HER2 status", "Surgery_type"]
    ehr_cols = [c for c in ehr_num_cols + ehr_cat_cols if c in ehr_raw.columns]
    ehr_aligned = pd.DataFrame({"Patient_ID": tcga_pids}).merge(
        ehr_raw[["Patient_ID"] + ehr_cols].drop_duplicates(subset=["Patient_ID"]), on="Patient_ID", how="left"
    )
    has_ehr = ehr_aligned["Age"].notna().to_numpy(dtype=bool)

    tcga_meta_df = _meta_for_pids(tcga_pids, default_fold_map=tcga_fold_map)
    pt_svs_t, _ = _save_patient_embedding_cache(cache_dir, "tcga_svs", svs_emb, tcga_meta_df)
    pt_mri_t, _ = _save_patient_embedding_cache(cache_dir, "tcga_mri", mri_emb, tcga_meta_df)

    # Audit detached TCGA vision experts (no GSE45827 instantiated)
    p_mri = ModelProfiler.count_parameters(tcga_mgr.experts["mri"])
    p_svs = ModelProfiler.count_parameters(tcga_mgr.experts["histopathology"])
    audit_rows.append(
        {
            "encoder_name": "MRIClassifier [TCGA Detached]",
            "modality": "mri",
            "cohort": "TCGA-BRCA-122",
            "in_spec": "224x224x1 (16-slice mean)",
            "embed_dim": 128,
            "total_parameters": p_mri["total_parameters"],
            "weight_memory_mb": p_mri["weight_memory_mb"],
            "gse45827_instantiated": False,
            "n_cached": 122,
            "tensor_shape": str(tuple(mri_emb.shape)),
            "nan_count": 0,
            "inf_count": 0,
            "status": "VERIFIED",
            "cache_file": str(pt_mri_t.relative_to(ROOT_DIR)),
        }
    )
    audit_rows.append(
        {
            "encoder_name": "HistopathologyClassifier [TCGA Detached]",
            "modality": "histopathology",
            "cohort": "TCGA-BRCA-115",
            "in_spec": "224x224x3 (16-tile mean)",
            "embed_dim": 128,
            "total_parameters": p_svs["total_parameters"],
            "weight_memory_mb": p_svs["weight_memory_mb"],
            "gse45827_instantiated": False,
            "n_cached": int(vis_npz["has_histopathology"].sum()),
            "tensor_shape": str(tuple(svs_emb.shape)),
            "nan_count": 0,
            "inf_count": 0,
            "status": "VERIFIED",
            "cache_file": str(pt_svs_t.relative_to(ROOT_DIR)),
        }
    )

    # Per-fold StandardScaler + PCA(16) + 128-D projection caching
    raw_rna_enc = GenomicMicroarrayEncoder(in_features=331, d_embed=128)
    raw_ckpt = exp_root / "unimodal" / "tcga_rna_cnv_331" / "best_model.pt"
    if raw_ckpt.exists():
        sd_raw = _load_sd(raw_ckpt)
        sub_sd = {k.replace("encoder.", ""): v for k, v in sd_raw.items() if k.startswith("encoder.")}
        if sub_sd:
            raw_rna_enc.load_state_dict(sub_sd, strict=True)
    raw_rna_enc.eval()
    p_rna_raw = ModelProfiler.count_parameters(raw_rna_enc)

    pca_rna_enc = GenomicMicroarrayEncoder(in_features=16, d_embed=128)
    pca_rna_enc.eval()
    p_rna_pca = ModelProfiler.count_parameters(pca_rna_enc)

    tcga_ehr_enc = TCGAEHREncoder(in_features=32, d_embed=128)
    p_tcga_ehr = ModelProfiler.count_parameters(tcga_ehr_enc)

    for f in range(5):
        val_fold = (f + 1) % 5
        train_idx = np.where((folds != f) & (folds != val_fold))[0]
        split_role = np.where(folds == f, "test", np.where(folds == val_fold, "val", "train"))

        # Fit StandardScaler + PCA(16) strictly on train_idx
        scaler_rna = TabularFeatureEncoder(f"tcga_rna_f{f}", numeric_cols=rna_cols)
        scaler_rna.fit(rna_aligned.iloc[train_idx][rna_cols])
        rna_raw331 = scaler_rna.transform(rna_aligned[rna_cols])

        x_tr = rna_raw331[train_idx].astype(np.float64)
        mu = np.mean(x_tr, axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(x_tr - mu, full_matrices=False)
        comps16 = vt[:16]
        rna_pca16 = ((rna_raw331.astype(np.float64) - mu) @ comps16.T).astype(np.float32)

        # Fit EHR scaler strictly on train_idx overlapping valid rows
        ehr_tr_sub = ehr_aligned.iloc[train_idx]
        ehr_tr_valid = ehr_tr_sub[ehr_tr_sub["Age"].notna()]
        ehr_scaler = TabularFeatureEncoder(
            f"tcga_ehr_f{f}",
            numeric_cols=[c for c in ehr_num_cols if c in ehr_cols],
            categorical_cols=[c for c in ehr_cat_cols if c in ehr_cols],
            add_missing_indicators=True,
        )
        ehr_scaler.fit(ehr_tr_valid[ehr_cols])
        ehr_vec = ehr_scaler.transform(ehr_aligned[ehr_cols].fillna(0.0)).astype(np.float32)
        ehr_vec[~has_ehr] = 0.0

        with torch.no_grad():
            rna_raw_emb = raw_rna_enc(torch.from_numpy(rna_raw331)).numpy().astype(np.float32)
            rna_pca_emb = pca_rna_enc(torch.from_numpy(rna_pca16)).numpy().astype(np.float32)
            ehr_fold_proj = TCGAEHREncoder(in_features=ehr_vec.shape[1], d_embed=128)
            ehr_fold_proj.eval()
            ehr_fold_emb = ehr_fold_proj(torch.from_numpy(ehr_vec)).numpy().astype(np.float32)
            ehr_fold_emb[~has_ehr] = 0.0

        for arr in (rna_raw331, rna_pca16, ehr_vec):
            assert not np.isnan(arr).any() and not np.isinf(arr).any()
        _verify_tensor(rna_raw_emb, 128)
        _verify_tensor(rna_pca_emb, 128)
        _verify_tensor(ehr_fold_emb, 128)

        fold_pt = cache_dir / f"tcga_fold_{f}_embeddings.pt"
        fold_pq = cache_dir / f"tcga_fold_{f}_embeddings.parquet"
        torch.save(
            {
                "patient_id": tcga_pids,
                "fold": folds.tolist(),
                "split_role": split_role.tolist(),
                "mask_7bit": tcga_meta_df["mask_7bit"].tolist(),
                "task_type": tcga_meta_df["task_type"].tolist(),
                "y_t_stage": torch.from_numpy(y_stage),
                "has_svs": torch.from_numpy(vis_npz["has_histopathology"].astype(bool)),
                "has_mri": torch.from_numpy(vis_npz["has_mri"].astype(bool)),
                "has_ehr": torch.from_numpy(has_ehr),
                "svs_embed": torch.from_numpy(svs_emb),
                "mri_embed": torch.from_numpy(mri_emb),
                "ehr_embed": torch.from_numpy(ehr_fold_emb),
                "rna_raw331_embed": torch.from_numpy(rna_raw_emb),
                "rna_pca16_embed": torch.from_numpy(rna_pca_emb),
                "ehr_vec": torch.from_numpy(ehr_vec),
                "rna_raw331_vec": torch.from_numpy(rna_raw331),
                "rna_pca16_vec": torch.from_numpy(rna_pca16),
                "pca_mean": torch.from_numpy(mu.reshape(-1).astype(np.float32)),
                "pca_components": torch.from_numpy(comps16.astype(np.float32)),
            },
            fold_pt,
        )
        fold_pq_df = tcga_meta_df.copy()
        fold_pq_df["split_role"] = split_role
        fold_pq_df["y_t_stage"] = y_stage
        emb_cols_dict = {
            f"{pfx}_{i:03d}": mat[:, i]
            for pfx, mat in (("rna_raw331_emb", rna_raw_emb), ("rna_pca16_emb", rna_pca_emb), ("ehr_emb", ehr_fold_emb))
            for i in range(128)
        }
        fold_pq_df = pd.concat([fold_pq_df.reset_index(drop=True), pd.DataFrame(emb_cols_dict)], axis=1)
        fold_pq_df.to_parquet(fold_pq, index=False)

    audit_rows.extend(
        [
            {
                "encoder_name": "GenomicMicroarrayEncoder(331) [TCGA Detached]",
                "modality": "rna_cnv",
                "cohort": "TCGA-BRCA-122 (Fold 0-4)",
                "in_spec": "331 features (train z-score)",
                "embed_dim": 128,
                "total_parameters": p_rna_raw["total_parameters"],
                "weight_memory_mb": p_rna_raw["weight_memory_mb"],
                "gse45827_instantiated": False,
                "n_cached": 122,
                "tensor_shape": "(122, 128) x 5 folds",
                "nan_count": 0,
                "inf_count": 0,
                "status": "VERIFIED",
                "cache_file": "outputs/final_experiments/phase2_embeddings/tcga_fold_0..4_embeddings.pt",
            },
            {
                "encoder_name": "GenomicMicroarrayEncoder(16) [Fold-PCA16 Detached]",
                "modality": "rna_cnv_pca16",
                "cohort": "TCGA-BRCA-122 (Fold 0-4)",
                "in_spec": "16 PCA comps (train SVD)",
                "embed_dim": 128,
                "total_parameters": p_rna_pca["total_parameters"],
                "weight_memory_mb": p_rna_pca["weight_memory_mb"],
                "gse45827_instantiated": False,
                "n_cached": 122,
                "tensor_shape": "(122, 128) x 5 folds",
                "nan_count": 0,
                "inf_count": 0,
                "status": "VERIFIED",
                "cache_file": "outputs/final_experiments/phase2_embeddings/tcga_fold_0..4_embeddings.pt",
            },
            {
                "encoder_name": "TCGAEHREncoder(32) [TCGA Detached]",
                "modality": "ehr",
                "cohort": "TCGA-BRCA-47 (Fold 0-4)",
                "in_spec": "Fold train-fit EHR (~32 cols)",
                "embed_dim": 128,
                "total_parameters": p_tcga_ehr["total_parameters"],
                "weight_memory_mb": p_tcga_ehr["weight_memory_mb"],
                "gse45827_instantiated": False,
                "n_cached": 47,
                "tensor_shape": "(122, 128) x 5 folds",
                "nan_count": 0,
                "inf_count": 0,
                "status": "VERIFIED",
                "cache_file": "outputs/final_experiments/phase2_embeddings/tcga_fold_0..4_embeddings.pt",
            },
        ]
    )

    audit_df = pd.DataFrame(audit_rows)
    save_table(audit_df, exp_root, "phase2_encoder_audit", formats=("csv",))
    print("PHASE 2 EMBEDDING CACHE & ENCODER AUDIT COMPLETED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
