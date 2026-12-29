"""Clean, configurable PyTorch DataLoaders for all seven individual modalities."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.data.cache import MultiTierCache, compute_config_version
from src.datasets.patient_dataset import create_dataloader
from src.preprocessing.image import augment_image_tensor, preprocess_mask_tensor, preprocess_modality_image
from src.preprocessing.tabular import (
    TabularFeatureEncoder,
    load_clinical_wbcd_dataframe,
    load_ehr_brca_dataframe,
)
from src.utils.config import load_config
from src.utils.exceptions import DatasetError, ValidationError
from src.utils.paths import get_project_root, resolve_dataset_path

IMAGE_MODALITIES = ("mammography", "ultrasound", "mri", "histopathology")
TABULAR_MODALITIES = ("clinical", "ehr", "genomic")

GENOMIC_SUBTYPE_TO_IDX: Dict[str, int] = {
    "normal": 0,
    "basal": 1,
    "HER": 2,
    "luminal_A": 3,
    "luminal_B": 4,
    "cell_line": 5,
}


logger = logging.getLogger("BreastCancer-Multimodal-AI")


def _is_readable_image(path: Path) -> bool:
    try:
        if not path.exists() or path.stat().st_size == 0:
            return False
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def _apply_patient_sample_cap(
    df: pd.DataFrame,
    cap: Optional[int],
    base_dir: Path,
    seed: int = 42,
) -> pd.DataFrame:
    """Deterministically cap readable samples per (patient_id, label) without dropping any patient."""
    if cap is None or cap <= 0 or df.empty:
        return df.reset_index(drop=True)
    rng = np.random.RandomState(seed)
    chunks: List[pd.DataFrame] = []
    for _, grp in df.groupby(["patient_id", "label"], sort=True):
        order = rng.permutation(len(grp))
        chosen: List[int] = []
        for idx in order:
            rel_fp = str(grp.iloc[int(idx)]["file_path"])
            resolved = resolve_dataset_path(rel_fp, base_dir=base_dir, must_exist=False)
            if resolved is not None and _is_readable_image(resolved):
                chosen.append(int(idx))
                if len(chosen) >= cap:
                    break
            else:
                logger.warning("Skipping unreadable/corrupted image during patient sampling: %s", rel_fp)
        if chosen:
            chosen.sort()
            chunks.append(grp.iloc[chosen])
    return pd.concat(chunks, ignore_index=True) if chunks else df.iloc[0:0].copy()


def _load_tcga_mri_t_stage_labels(base_dir: Path) -> Dict[str, int]:
    """Derive binary pathologic tumor stage target (1 = T2/T3+, 0 = T1) from raw TCGA metadata."""
    demo_path = base_dir / "datasets" / "Vision_Genomic_Fusion" / "Clinical_Demographic_Data.csv"
    if not demo_path.exists():
        raise DatasetError(f"TCGA Clinical_Demographic_Data.csv not found: {demo_path}")
    demo = pd.read_csv(demo_path, usecols=["Patient_ID", "diagnoses_ajcc_pathologic_t"])
    mapping: Dict[str, int] = {}
    for i in range(len(demo)):
        pid = str(demo.iloc[i]["Patient_ID"]).strip()
        t_val = str(demo.iloc[i]["diagnoses_ajcc_pathologic_t"]).strip()
        is_t1_only = "T1" in t_val and "T2" not in t_val and "T3" not in t_val and "T4" not in t_val
        mapping[pid] = 0 if is_t1_only else 1
    return mapping


class UnimodalImageDataset(Dataset):
    """Unified config-driven Dataset for mammography, ultrasound, MRI, and histopathology."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        modality: str,
        config: Optional[Dict[str, Any]] = None,
        base_dir: Optional[Union[str, Path]] = None,
        include_mask: bool = False,
        dataset_name: Optional[str] = None,
        patient_sample_cap: Optional[int] = None,
        mri_target_task: Optional[str] = None,
        seed: int = 42,
        use_cache: bool = True,
        augment: bool = False,
    ) -> None:
        mod_key = modality.lower()
        if mod_key not in IMAGE_MODALITIES:
            raise ValidationError(f"Unsupported image modality: {modality!r}")
        self.modality = mod_key
        self.config = config if config is not None else load_config()
        self.base_dir = Path(base_dir).resolve() if base_dir is not None else get_project_root()
        self.include_mask = include_mask
        self.use_cache = use_cache
        self.augment = bool(augment)
        self.seed = int(seed)
        cache_cfg = self.config.get("cache", {})
        self.use_disk_cache = bool(cache_cfg.get("use_disk_cache", True))
        cache_dir = self.config.get("paths", {}).get("cache_dir", "outputs/cache/tensors")
        self._tensor_cache: Optional[MultiTierCache] = (
            MultiTierCache(
                memory_capacity=int(cache_cfg.get("memory_capacity", 2048)),
                disk_dir=self.base_dir / cache_dir,
                config_version=compute_config_version(self.config.get("preprocessing", {})),
            )
            if use_cache
            else None
        )

        sub = manifest_df[manifest_df["modality"].astype(str).str.lower() == mod_key].copy()
        if dataset_name is not None and "dataset_name" in sub.columns:
            sub = sub[sub["dataset_name"].astype(str) == dataset_name].copy()
        if "is_corrupted" in sub.columns:
            sub = sub[~sub["is_corrupted"].astype(bool)]
        if mod_key == "mri" and mri_target_task == "pathologic_t_ge_2":
            t_map = _load_tcga_mri_t_stage_labels(self.base_dir)
            sub = sub.copy()
            sub["label"] = sub["patient_id"].astype(str).map(t_map).fillna(-1).astype(int)
            sub = sub[sub["label"] >= 0]
        sub = _apply_patient_sample_cap(sub, cap=patient_sample_cap, base_dir=self.base_dir, seed=seed)
        self.records: List[Dict[str, Any]] = sub.reset_index(drop=True).to_dict(orient="records")

        size = (
            self.config.get("preprocessing", {})
            .get("image_targets", {})
            .get(mod_key, {})
            .get("size", [224, 224])
        )
        self.target_size = (int(size[0]), int(size[1]))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        cache_key = f"{self.modality}|{self.target_size[0]}x{self.target_size[1]}|{rec['file_path']}"
        cached = self._tensor_cache.get(cache_key) if self._tensor_cache is not None else None
        if cached is not None:
            image_t = torch.from_numpy(np.asarray(cached, dtype=np.float32).copy())
        else:
            img_path = resolve_dataset_path(rec["file_path"], base_dir=self.base_dir, must_exist=True)
            assert img_path is not None
            image_t = preprocess_modality_image(img_path, modality=self.modality, config=self.config, augment=False)
            if self._tensor_cache is not None:
                arr = image_t.numpy()
                self._tensor_cache.put_memory(cache_key, arr)
                if self.use_disk_cache:
                    self._tensor_cache.put_disk(cache_key, arr)
        if self.augment:
            image_t = augment_image_tensor(image_t, seed=self.seed + idx)

        item: Dict[str, Any] = {
            "image": image_t,
            "label": torch.tensor(int(rec["label"]), dtype=torch.long),
            "patient_id": str(rec["patient_id"]),
            "sample_id": str(rec["sample_id"]),
            "modality": self.modality,
            "subtype_label": str(rec.get("subtype_label", "")),
        }
        if self.include_mask:
            raw_mask = rec.get("mask_path")
            if raw_mask is not None and not pd.isna(raw_mask) and str(raw_mask).strip() != "":
                mask_p = resolve_dataset_path(str(raw_mask), base_dir=self.base_dir, must_exist=False)
                if mask_p is not None:
                    item["mask"] = preprocess_mask_tensor(mask_p, target_size=self.target_size)
                else:
                    item["mask"] = torch.zeros((1, self.target_size[0], self.target_size[1]), dtype=torch.float32)
            else:
                item["mask"] = torch.zeros((1, self.target_size[0], self.target_size[1]), dtype=torch.float32)
        return item


class MammographyDataset(UnimodalImageDataset):
    """CBIS-DDSM screening mammography Dataset."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        config: Optional[Dict[str, Any]] = None,
        base_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        super().__init__(manifest_df=manifest_df, modality="mammography", config=config, base_dir=base_dir)


class UltrasoundDataset(UnimodalImageDataset):
    """BUSI breast ultrasound Dataset with optional GT lesion segmentation masks."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        config: Optional[Dict[str, Any]] = None,
        base_dir: Optional[Union[str, Path]] = None,
        include_mask: bool = True,
    ) -> None:
        super().__init__(
            manifest_df=manifest_df,
            modality="ultrasound",
            config=config,
            base_dir=base_dir,
            include_mask=include_mask,
        )


class MRIDataset(UnimodalImageDataset):
    """TCGA-BRCA DCE-MRI slice Dataset."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        config: Optional[Dict[str, Any]] = None,
        base_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        super().__init__(manifest_df=manifest_df, modality="mri", config=config, base_dir=base_dir)


class HistopathologyDataset(UnimodalImageDataset):
    """Histopathology WSI H&E patch Dataset (IDC / TCGA-BRCA SVS patches)."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        config: Optional[Dict[str, Any]] = None,
        base_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        super().__init__(manifest_df=manifest_df, modality="histopathology", config=config, base_dir=base_dir)


class ManifestTabularDataset(Dataset):
    """Base Dataset aligning manifest patient_ids with raw tabular features via TabularFeatureEncoder."""

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        patient_ids: List[str],
        sample_ids: List[str],
        modality: str,
        encoder: TabularFeatureEncoder,
        subtype_labels: Optional[List[str]] = None,
    ) -> None:
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.patient_ids = patient_ids
        self.sample_ids = sample_ids
        self.modality = modality
        self.encoder = encoder
        self.subtype_labels = subtype_labels or [""] * len(patient_ids)
        self.subtype_targets = torch.tensor(
            [GENOMIC_SUBTYPE_TO_IDX.get(s, -1) for s in self.subtype_labels],
            dtype=torch.long,
        )

    def __len__(self) -> int:
        return int(self.features.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "features": self.features[idx],
            "label": self.labels[idx],
            "subtype_target": self.subtype_targets[idx],
            "patient_id": self.patient_ids[idx],
            "sample_id": self.sample_ids[idx],
            "modality": self.modality,
            "subtype_label": self.subtype_labels[idx],
        }


def build_clinical_dataset(
    manifest_df: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None,
    encoder: Optional[TabularFeatureEncoder] = None,
    base_dir: Optional[Union[str, Path]] = None,
) -> ManifestTabularDataset:
    """Build Clinical (WBCD FNA) Dataset aligned to manifest patient_ids with train-only scaling."""
    _ = config
    root = Path(base_dir).resolve() if base_dir is not None else get_project_root()
    sub = manifest_df[manifest_df["modality"].astype(str).str.lower() == "clinical"].reset_index(drop=True)
    if sub.empty:
        raise DatasetError("No 'clinical' rows found in supplied manifest DataFrame.")

    raw_df, feature_cols = load_clinical_wbcd_dataframe(root / "datasets" / "Clinical" / "data.csv")
    raw_df = raw_df.copy()
    raw_df["patient_id"] = raw_df["id"].apply(lambda x: f"CLIN_{str(x).strip()}")
    merged = sub[["sample_id", "patient_id", "label", "subtype_label"]].merge(
        raw_df[["patient_id"] + feature_cols], on="patient_id", how="inner"
    )
    if merged.empty:
        raise DatasetError("Failed to join Clinical manifest rows with raw WBCD records.")

    enc = encoder
    if enc is None:
        enc = TabularFeatureEncoder(name="clinical_wbcd", numeric_cols=feature_cols)
        enc.fit(merged[feature_cols])
    x_mat = enc.transform(merged[feature_cols])
    return ManifestTabularDataset(
        features=x_mat,
        labels=merged["label"].to_numpy(dtype=np.int64),
        patient_ids=[str(x) for x in merged["patient_id"].tolist()],
        sample_ids=[str(x) for x in merged["sample_id"].tolist()],
        modality="clinical",
        encoder=enc,
        subtype_labels=[str(x) for x in merged["subtype_label"].tolist()],
    )


def build_ehr_dataset(
    manifest_df: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None,
    encoder: Optional[TabularFeatureEncoder] = None,
    drop_missing_targets: bool = True,
    base_dir: Optional[Union[str, Path]] = None,
) -> ManifestTabularDataset:
    """Build EHR (TCGA-BRCA BRCA.csv) Dataset aligned to manifest patient_ids."""
    cfg = config if config is not None else load_config()
    root = Path(base_dir).resolve() if base_dir is not None else get_project_root()
    ehr_cfg = cfg.get("preprocessing", {}).get("tabular", {}).get("ehr", {})
    num_cols = list(ehr_cfg.get("numeric_columns", ["Age", "Protein1", "Protein2", "Protein3", "Protein4"]))
    cat_cols = list(
        ehr_cfg.get(
            "categorical_columns",
            ["Gender", "Tumour_Stage", "Histology", "ER status", "PR status", "HER2 status", "Surgery_type"],
        )
    )

    sub = manifest_df[manifest_df["modality"].astype(str).str.lower() == "ehr"].reset_index(drop=True)
    if drop_missing_targets:
        sub = sub[sub["label"] >= 0].reset_index(drop=True)
    if sub.empty:
        raise DatasetError("No eligible 'ehr' rows found in supplied manifest DataFrame.")

    raw_df = load_ehr_brca_dataframe(
        root / "datasets" / "EHR" / "BRCA.csv",
        drop_missing_targets=drop_missing_targets,
        deduplicate=True,
    )
    raw_df = raw_df.copy()
    raw_df["patient_id"] = raw_df["Patient_ID"].astype(str).str.strip()
    keep_cols = [c for c in num_cols + cat_cols if c in raw_df.columns]
    merged = sub[["sample_id", "patient_id", "label", "subtype_label"]].merge(
        raw_df[["patient_id"] + keep_cols], on="patient_id", how="inner"
    )
    if merged.empty:
        raise DatasetError("Failed to join EHR manifest rows with BRCA.csv records.")

    enc = encoder
    if enc is None:
        enc = TabularFeatureEncoder(
            name="ehr_brca",
            numeric_cols=[c for c in num_cols if c in merged.columns],
            categorical_cols=[c for c in cat_cols if c in merged.columns],
            add_missing_indicators=True,
        )
        enc.fit(merged[keep_cols])
    x_mat = enc.transform(merged[keep_cols])
    return ManifestTabularDataset(
        features=x_mat,
        labels=merged["label"].to_numpy(dtype=np.int64),
        patient_ids=[str(x) for x in merged["patient_id"].tolist()],
        sample_ids=[str(x) for x in merged["sample_id"].tolist()],
        modality="ehr",
        encoder=enc,
        subtype_labels=[str(x) for x in merged["subtype_label"].tolist()],
    )


def build_genomic_dataset(
    manifest_df: pd.DataFrame,
    config: Optional[Dict[str, Any]] = None,
    encoder: Optional[TabularFeatureEncoder] = None,
    exclude_cell_lines: bool = False,
    base_dir: Optional[Union[str, Path]] = None,
) -> ManifestTabularDataset:
    """Build Genomic (GSE45827 microarray) Dataset aligned to manifest patient_ids."""
    cfg = config if config is not None else load_config()
    root = Path(base_dir).resolve() if base_dir is not None else get_project_root()
    gen_cfg = cfg.get("preprocessing", {}).get("tabular", {}).get("genomic", {})

    sub = manifest_df[manifest_df["modality"].astype(str).str.lower() == "genomic"].reset_index(drop=True)
    if exclude_cell_lines and "is_cell_line" in sub.columns:
        sub = sub[~sub["is_cell_line"].astype(bool)].reset_index(drop=True)
    if sub.empty:
        raise DatasetError("No eligible 'genomic' rows found in supplied manifest DataFrame.")

    csv_path = root / "datasets" / "Genomic" / "Breast_GSE45827.csv"
    with open(csv_path, "r", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        probe_cols = header[2:]
        pid_to_vec: Dict[str, np.ndarray] = {}
        target_pids = set(sub["patient_id"].astype(str).tolist())
        for row in reader:
            pid_g = f"GSE_{int(float(row[0]))}"
            if pid_g in target_pids:
                vals = [float(x) if x not in ("", "NA", "nan", "NaN") else np.nan for x in row[2:]]
                pid_to_vec[pid_g] = np.asarray(vals, dtype=np.float32)

    kept_rows = [sub.iloc[i] for i in range(len(sub)) if str(sub.iloc[i]["patient_id"]) in pid_to_vec]
    if not kept_rows:
        raise DatasetError("Failed to join Genomic manifest rows with Breast_GSE45827.csv.")

    mat = np.vstack([pid_to_vec[str(r["patient_id"])] for r in kept_rows])
    feat_df = pd.DataFrame(mat, columns=probe_cols)

    enc = encoder
    if enc is None:
        enc = TabularFeatureEncoder(
            name="genomic_gse45827",
            numeric_cols=probe_cols,
            apply_log2p1=bool(gen_cfg.get("apply_log2p1", False)),
            variance_threshold=float(gen_cfg.get("variance_threshold", 0.0)),
        )
        enc.fit(feat_df)
    x_mat = enc.transform(feat_df)
    return ManifestTabularDataset(
        features=x_mat,
        labels=np.asarray([int(r["label"]) for r in kept_rows], dtype=np.int64),
        patient_ids=[str(r["patient_id"]) for r in kept_rows],
        sample_ids=[str(r["sample_id"]) for r in kept_rows],
        modality="genomic",
        encoder=enc,
        subtype_labels=[str(r["subtype_label"]) for r in kept_rows],
    )


def create_modality_dataloader(
    modality: str,
    manifest_df: pd.DataFrame,
    split: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    encoder: Optional[TabularFeatureEncoder] = None,
    batch_size: Optional[int] = None,
    shuffle: Optional[bool] = None,
    num_workers: Optional[int] = None,
    pin_memory: Optional[bool] = None,
    base_dir: Optional[Union[str, Path]] = None,
    include_mask: bool = True,
    dataset_name: Optional[str] = None,
    patient_sample_cap: Optional[int] = None,
    mri_target_task: Optional[str] = None,
    exclude_cell_lines: bool = True,
    augment_train: bool = False,
    distributed: bool = False,
    persistent_workers: Optional[bool] = None,
    prefetch_factor: Optional[int] = None,
    balance_classes: bool = False,
) -> Tuple[Dataset, DataLoader, Optional[TabularFeatureEncoder]]:
    """Unified factory instantiating a Dataset & DataLoader for any of the 7 modalities."""
    cfg = config if config is not None else load_config()
    seed = int(cfg.get("project", {}).get("random_seed", 42))
    mod_key = modality.lower()
    sub_df = manifest_df if split is None else manifest_df[manifest_df["split"] == split].reset_index(drop=True)
    do_augment = bool(augment_train and split == "train")

    fitted_encoder = encoder
    if mod_key in IMAGE_MODALITIES:
        img_ds = UnimodalImageDataset(
            manifest_df=sub_df,
            modality=mod_key,
            config=cfg,
            base_dir=base_dir,
            include_mask=(include_mask and mod_key == "ultrasound"),
            dataset_name=dataset_name,
            patient_sample_cap=patient_sample_cap,
            mri_target_task=mri_target_task,
            seed=seed,
            augment=do_augment,
        )
        ds: Dataset = img_ds
        ds_labels = [int(r["label"]) for r in img_ds.records]
    elif mod_key == "clinical":
        tab_ds = build_clinical_dataset(sub_df, config=cfg, encoder=encoder, base_dir=base_dir)
        ds = tab_ds
        fitted_encoder = tab_ds.encoder
        ds_labels = tab_ds.labels.tolist()
    elif mod_key == "ehr":
        tab_ds = build_ehr_dataset(sub_df, config=cfg, encoder=encoder, base_dir=base_dir)
        ds = tab_ds
        fitted_encoder = tab_ds.encoder
        ds_labels = tab_ds.labels.tolist()
    elif mod_key == "genomic":
        tab_ds = build_genomic_dataset(
            sub_df,
            config=cfg,
            encoder=encoder,
            exclude_cell_lines=exclude_cell_lines,
            base_dir=base_dir,
        )
        ds = tab_ds
        fitted_encoder = tab_ds.encoder
        ds_labels = tab_ds.labels.tolist()
    else:
        raise ValidationError(f"Unknown modality: {modality!r}")

    dl_cfg = cfg.get("dataloader", {})
    bs = int(batch_size if batch_size is not None else dl_cfg.get("batch_size", 32))
    do_shuffle = bool(shuffle if shuffle is not None else (split == "train" and dl_cfg.get("shuffle_train", True)))
    workers = int(num_workers if num_workers is not None else dl_cfg.get("num_workers", 0))
    pin = bool(pin_memory if pin_memory is not None else dl_cfg.get("pin_memory", False))
    persist = bool(persistent_workers if persistent_workers is not None else dl_cfg.get("persistent_workers", False))
    prefetch = prefetch_factor if prefetch_factor is not None else dl_cfg.get("prefetch_factor")

    loader = create_dataloader(
        dataset=ds,
        batch_size=bs,
        shuffle=do_shuffle,
        num_workers=workers,
        pin_memory=pin,
        distributed=distributed,
        persistent_workers=persist,
        prefetch_factor=int(prefetch) if prefetch is not None else None,
        balance_classes=balance_classes,
        labels=ds_labels,
        seed=seed,
        use_multimodal_collate=False,
    )
    return ds, loader, fitted_encoder
