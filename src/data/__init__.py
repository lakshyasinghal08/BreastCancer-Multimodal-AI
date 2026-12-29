"""Data splitting, caching, and tabular repository utilities."""

from src.data.cache import MultiTierCache, compute_config_version
from src.data.inventory import run_raw_dataset_audit
from src.data.patient_mapping import (
    MultimodalPairingEngine,
    UnifiedPatientRecord,
    enrich_manifest_with_patient_masks,
)
from src.data.splits import (
    build_patient_split_frame,
    generate_kfold_manifest,
    load_split_manifest,
    reconstruct_project_splits,
    stratified_patient_split,
    summarize_splits,
    verify_zero_patient_leakage,
)
from src.data.tabular_repository import TabularAndGenomicRepository, TabularPipeline

__all__ = [
    "MultiTierCache",
    "MultimodalPairingEngine",
    "TabularAndGenomicRepository",
    "TabularPipeline",
    "UnifiedPatientRecord",
    "build_patient_split_frame",
    "compute_config_version",
    "enrich_manifest_with_patient_masks",
    "generate_kfold_manifest",
    "load_split_manifest",
    "reconstruct_project_splits",
    "run_raw_dataset_audit",
    "stratified_patient_split",
    "summarize_splits",
    "verify_zero_patient_leakage",
]
