"""PyTorch Dataset classes and collation helpers for unimodal and multimodal cohorts."""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torch.utils.data.distributed import DistributedSampler

from src.datasets.package import MODALITIES, MultimodalTensorFactory, MultimodalTensorPackage


class TabularTensorDataset(Dataset):
    """Lightweight PyTorch Dataset wrapping standardized tabular feature arrays."""

    def __init__(self, features: np.ndarray, labels: np.ndarray) -> None:
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return int(self.features.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]


class WisconsinClinicalDataset(TabularTensorDataset):
    """PyTorch Dataset for Wisconsin Breast Cancer Diagnostic FNA tabular features."""


class TCGAEHRDataset(TabularTensorDataset):
    """PyTorch Dataset for BRCA clinical/EHR records."""


class GenomicDataset(TabularTensorDataset):
    """PyTorch Dataset for gene expression microarray or RNA-Seq matrices."""


class MultimodalPatientDataset(Dataset):
    """Patient-level PyTorch Dataset backed by MultimodalTensorFactory."""

    def __init__(
        self,
        factory: MultimodalTensorFactory,
        patient_ids: Optional[List[str]] = None,
    ) -> None:
        self.factory = factory
        self.patient_ids = patient_ids if patient_ids is not None else factory.patients

    def __len__(self) -> int:
        return len(self.patient_ids)

    def __getitem__(self, idx: int) -> MultimodalTensorPackage:
        return self.factory.build_tensor_package(self.patient_ids[idx], use_cache=True)


def multimodal_collate_fn(
    batch: List[MultimodalTensorPackage],
    clinical_dim: int = 30,
    ehr_dim: int = 16,
    genomic_dim: int = 331,
) -> Dict[str, Any]:
    """Collate heterogeneous MultimodalTensorPackage samples into padded model batches."""
    tensors_dict: Dict[str, torch.Tensor] = {}

    for mod in MODALITIES:
        items: List[torch.Tensor] = []
        for pkg in batch:
            tensor = pkg.tensors.get(mod)
            if tensor is None:
                if mod in ("mammography", "ultrasound", "mri"):
                    tensor = torch.zeros(1, 224, 224, dtype=torch.float32)
                elif mod == "histopathology":
                    tensor = torch.zeros(3, 224, 224, dtype=torch.float32)
                elif mod == "clinical":
                    tensor = torch.zeros(clinical_dim, dtype=torch.float32)
                elif mod == "ehr":
                    tensor = torch.zeros(ehr_dim, dtype=torch.float32)
                elif mod == "genomic":
                    tensor = torch.zeros(genomic_dim, dtype=torch.float32)
            elif not isinstance(tensor, torch.Tensor):
                tensor = torch.tensor(tensor, dtype=torch.float32)
            else:
                tensor = tensor.float()

            if mod in ("mammography", "ultrasound", "mri", "histopathology") and (
                tensor.shape[-2] != 224 or tensor.shape[-1] != 224
            ):
                tensor = F.interpolate(
                    tensor.unsqueeze(0), size=(224, 224), mode="bilinear", align_corners=False
                ).squeeze(0)

            items.append(tensor)
        tensors_dict[mod] = torch.stack(items, dim=0)

    masks = torch.stack(
        [
            pkg.modality_mask
            if isinstance(pkg.modality_mask, torch.Tensor)
            else torch.tensor(pkg.modality_mask, dtype=torch.float32)
            for pkg in batch
        ],
        dim=0,
    )
    targets = torch.tensor([pkg.diagnosis_label for pkg in batch], dtype=torch.long)
    patient_ids = [pkg.patient_id for pkg in batch]

    return {
        "tensors": tensors_dict,
        "modality_mask": masks,
        "targets": targets,
        "patient_ids": patient_ids,
    }


def deterministic_worker_init(worker_id: int) -> None:
    """Seed NumPy and Python stdlib RNG deterministically per DataLoader worker."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_weighted_sampler(labels: Sequence[int]) -> Optional[WeightedRandomSampler]:
    """Build an inverse-frequency WeightedRandomSampler for imbalanced splits."""
    if not labels:
        return None
    arr = np.asarray(labels, dtype=np.int64)
    unique_vals, counts = np.unique(arr, return_counts=True)
    if len(unique_vals) <= 1:
        return None
    weight_map = {int(val): 1.0 / float(cnt) for val, cnt in zip(unique_vals, counts)}
    sample_weights = torch.tensor([weight_map[int(lbl)] for lbl in arr], dtype=torch.double)
    return WeightedRandomSampler(weights=sample_weights, num_samples=len(arr), replacement=True)


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    distributed: bool = False,
    persistent_workers: bool = False,
    prefetch_factor: Optional[int] = None,
    balance_classes: bool = False,
    labels: Optional[Sequence[int]] = None,
    seed: int = 42,
    use_multimodal_collate: bool = True,
) -> DataLoader:
    """Build a reproducible DataLoader with optional distributed, balanced, and prefetch support."""
    sampler = None
    effective_shuffle = bool(shuffle)
    if distributed and torch.distributed.is_available() and torch.distributed.is_initialized():
        sampler = DistributedSampler(dataset, shuffle=effective_shuffle, seed=seed)
        effective_shuffle = False
    elif balance_classes and labels is not None:
        sampler = build_weighted_sampler(labels)
        if sampler is not None:
            effective_shuffle = False

    gen = torch.Generator()
    gen.manual_seed(int(seed))
    workers = max(0, int(num_workers))
    eff_collate = multimodal_collate_fn if use_multimodal_collate else None
    eff_worker_init = deterministic_worker_init if workers > 0 else None
    eff_persistent = bool(persistent_workers and workers > 0)
    eff_prefetch = int(prefetch_factor) if (workers > 0 and prefetch_factor is not None) else None

    return DataLoader(
        dataset,
        batch_size=max(1, int(batch_size)),
        shuffle=effective_shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=workers,
        collate_fn=eff_collate,
        pin_memory=bool(pin_memory),
        worker_init_fn=eff_worker_init,
        generator=gen,
        prefetch_factor=eff_prefetch,
        persistent_workers=eff_persistent,
    )
