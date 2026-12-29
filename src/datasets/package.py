"""Multimodal tensor packaging and lazy patient-level tensor factory."""

from __future__ import annotations

import logging
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch

from src.data.cache import MultiTierCache
from src.data.tabular_repository import TabularAndGenomicRepository
from src.preprocessing.image import preprocess_modality_image
from src.utils.paths import get_project_root, resolve_dataset_path

logger = logging.getLogger("BreastCancer-Multimodal-AI")

MODALITIES: Tuple[str, ...] = (
    "mammography",
    "ultrasound",
    "histopathology",
    "mri",
    "clinical",
    "ehr",
    "genomic",
)
MODALITY_INDEX: Dict[str, int] = {name: idx for idx, name in enumerate(MODALITIES)}


class MultimodalTensorPackage:
    """Immutable sample container holding tensors, availability mask, and metadata."""

    def __init__(
        self,
        patient_id: str,
        diagnosis_label: int,
        modality_mask: np.ndarray,
        modality_confidence: np.ndarray,
        tensors: Dict[str, Optional[torch.Tensor]],
        dataset_provenance: List[str],
        sample_metadata: Dict[str, Any],
        modality_count: int,
        completeness_score: float,
        quality_indicators: Dict[str, float],
    ) -> None:
        self.patient_id = patient_id
        self.diagnosis_label = diagnosis_label
        self.modality_mask = modality_mask
        self.modality_confidence = modality_confidence
        self.tensors = tensors
        self.dataset_provenance = dataset_provenance
        self.sample_metadata = sample_metadata
        self.modality_count = modality_count
        self.completeness_score = completeness_score
        self.quality_indicators = quality_indicators

    def is_available(self, modality: str) -> bool:
        """Return True when the specified modality is present for this patient."""
        idx = MODALITY_INDEX.get(modality, -1)
        if idx == -1:
            return False
        return bool(self.modality_mask[idx] == 1.0)


class MultimodalTensorFactory:
    """Lazy patient-indexed multimodal tensor builder with LRU in-memory caching."""

    def __init__(
        self,
        manifest_df: pd.DataFrame,
        tabular_repo: TabularAndGenomicRepository,
        base_dir: Optional[Union[str, Path]] = None,
        cache_capacity: int = 500,
        cache_dir: Optional[Union[str, Path]] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.base_dir = Path(base_dir).resolve() if base_dir else get_project_root()
        self.tabular_repo = tabular_repo
        self.manifest = manifest_df
        self._path_cache: Dict[str, Optional[Path]] = {}
        self.cache_capacity = max(1, int(cache_capacity))
        self.config = config or {}
        self.tensor_cache = MultiTierCache(
            memory_capacity=self.cache_capacity,
            disk_dir=cache_dir or "outputs/cache/tensors",
        )
        self.mem_cache: OrderedDict[str, MultimodalTensorPackage] = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0

        self.patient_records: Dict[str, List[Dict[str, Any]]] = {}
        self.patient_diagnoses: Dict[str, int] = {}
        self.patient_cohorts: Dict[str, set[str]] = {}
        self._index_manifest()

    def _index_manifest(self) -> None:
        has_mod = "modality" in self.manifest.columns
        has_fp = "file_path" in self.manifest.columns
        has_lbl = "label" in self.manifest.columns
        has_coh = "cohort" in self.manifest.columns

        pids = self.manifest["patient_id"].values
        sids = self.manifest["sample_id"].values
        mods = self.manifest["modality"].values if has_mod else self.manifest["detected_modality"].values
        fps = self.manifest["file_path"].values if has_fp else self.manifest["image_path"].values

        if has_lbl:
            lbls = self.manifest["label"].values
        else:
            diag_str = self.manifest["diagnosis_label"].astype(str).str.lower()
            lbls = diag_str.apply(
                lambda x: 1 if ("malignant" in x or "idc" in x or "carcinoma" in x) else 0
            ).values

        cohs = self.manifest["cohort"].values if has_coh else self.manifest["dataset_name"].values
        patient_modalities: Dict[str, set[str]] = {}

        for i in range(len(pids)):
            raw_pid = pids[i]
            mod_str = str(mods[i]).lower()
            if pd.isna(raw_pid) or str(raw_pid).strip().lower() in {"", "nan", "none"}:
                pid = f"US_{sids[i]}" if mod_str == "ultrasound" else f"SMP_{sids[i]}"
            else:
                pid = str(raw_pid).strip()

            if pid not in self.patient_records:
                self.patient_records[pid] = []
                self.patient_cohorts[pid] = set()
                patient_modalities[pid] = set()

            self.patient_cohorts[pid].add(str(cohs[i]))
            self.patient_diagnoses[pid] = int(lbls[i])

            if mod_str not in patient_modalities[pid]:
                self.patient_records[pid].append(
                    {
                        "sample_id": sids[i],
                        "modality": mod_str,
                        "file_path": str(fps[i]),
                        "label": int(lbls[i]),
                        "cohort": str(cohs[i]),
                    }
                )
                patient_modalities[pid].add(mod_str)

        self.patients = sorted(self.patient_records.keys())
        logger.info("Indexed %d unique patients from %d manifest rows.", len(self.patients), len(pids))

    def _resolve_path(self, rel_path: str) -> Optional[Path]:
        if rel_path in self._path_cache:
            return self._path_cache[rel_path]
        resolved = resolve_dataset_path(rel_path, base_dir=self.base_dir, must_exist=False)
        self._path_cache[rel_path] = resolved
        return resolved

    def build_tensor_package(self, patient_id: str, use_cache: bool = True) -> MultimodalTensorPackage:
        """Assemble tensors and availability mask for a single patient."""
        if use_cache and patient_id in self.mem_cache:
            self.cache_hits += 1
            self.mem_cache.move_to_end(patient_id)
            return self.mem_cache[patient_id]

        self.cache_misses += 1
        records = self.patient_records.get(patient_id, [])
        diagnosis = self.patient_diagnoses.get(patient_id, 0)
        cohorts = sorted(self.patient_cohorts.get(patient_id, set()))

        tensors: Dict[str, Optional[torch.Tensor]] = {m: None for m in MODALITIES}
        mask_vec = np.zeros(len(MODALITIES), dtype=np.float32)
        conf_vec = np.zeros(len(MODALITIES), dtype=np.float32)
        quality: Dict[str, float] = {}

        for rec in records:
            mod = rec["modality"]
            if mod not in ("mammography", "ultrasound", "histopathology", "mri") or tensors[mod] is not None:
                continue
            fp = self._resolve_path(rec["file_path"])
            if fp is None:
                continue
            cache_key = f"pkg_img::{mod}::{fp}"
            cached_arr = self.tensor_cache.get(cache_key)
            if cached_arr is not None:
                tensors[mod] = torch.from_numpy(np.array(cached_arr, dtype=np.float32, copy=True))
            else:
                img_t = preprocess_modality_image(fp, mod, config=self.config, augment=False)
                self.tensor_cache.put_memory(cache_key, img_t.numpy())
                tensors[mod] = img_t
            idx = MODALITY_INDEX[mod]
            mask_vec[idx] = 1.0
            conf_vec[idx] = 1.0
            quality[f"{mod}_valid"] = 1.0

        self._attach_tabular(patient_id, cohorts, tensors, mask_vec, conf_vec, quality)

        mod_count = int(mask_vec.sum())
        pkg = MultimodalTensorPackage(
            patient_id=patient_id,
            diagnosis_label=diagnosis,
            modality_mask=mask_vec,
            modality_confidence=conf_vec,
            tensors=tensors,
            dataset_provenance=cohorts,
            sample_metadata={"num_records": len(records)},
            modality_count=mod_count,
            completeness_score=float(mod_count / len(MODALITIES)),
            quality_indicators=quality,
        )

        if use_cache:
            if len(self.mem_cache) >= self.cache_capacity:
                self.mem_cache.popitem(last=False)
            self.mem_cache[patient_id] = pkg

        return pkg

    def _attach_tabular(
        self,
        patient_id: str,
        cohorts: List[str],
        tensors: Dict[str, Optional[torch.Tensor]],
        mask_vec: np.ndarray,
        conf_vec: np.ndarray,
        quality: Dict[str, float],
    ) -> None:
        mapping = [
            ("clinical", self.tabular_repo.clinical_by_patient, "CLIN_"),
            ("ehr", self.tabular_repo.ehr_by_patient, ""),
            ("genomic", self.tabular_repo.genomic_by_patient, "GSE_"),
        ]
        for mod, store, prefix in mapping:
            vec = store.get(patient_id)
            if vec is None and prefix and patient_id.startswith(prefix):
                vec = store.get(patient_id[len(prefix) :])
            if vec is None and prefix and not patient_id.startswith(prefix):
                vec = store.get(f"{prefix}{patient_id}")
            if vec is not None:
                tensors[mod] = torch.tensor(vec, dtype=torch.float32)
                idx = MODALITY_INDEX[mod]
                mask_vec[idx] = 1.0
                conf_vec[idx] = 1.0
                quality[f"{mod}_valid"] = 1.0
