"""Phase 3 Data Pipeline: Audit Repair, Universal Patient Mapping, Pairing, Stats, Diagnostics & Profiling."""

from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Set

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import psutil

from src.data.cache import MultiTierCache, compute_config_version
from src.data.patient_mapping import (
    MultimodalPairingEngine,
    enrich_manifest_with_patient_masks,
)
from src.data.splits import verify_zero_patient_leakage
from src.data.tabular_repository import TabularAndGenomicRepository
from src.datasets.modality_loaders import (
    IMAGE_MODALITIES,
    UnimodalImageDataset,
    build_clinical_dataset,
    build_ehr_dataset,
    build_genomic_dataset,
    create_modality_dataloader,
)
from src.datasets.package import MODALITIES, MultimodalTensorFactory
from src.datasets.patient_dataset import MultimodalPatientDataset, create_dataloader
from src.preprocessing.tabular import load_clinical_wbcd_dataframe, load_ehr_brca_dataframe
from src.utils.config import load_config
from src.utils.export import save_json, save_table
from src.utils.logging import setup_logging_from_config
from src.utils.paths import ensure_dir, get_project_root, resolve_project_path
from src.utils.reproducibility import set_deterministic_seed
from src.visualization.data_diagnostics import generate_data_diagnostic_figures

JPEG_MAGIC = b"\xff\xd8\xff"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _check_image_magic(path: Path) -> bool:
    """Fast file header verification without full pixel decode."""
    try:
        if not path.exists() or path.stat().st_size == 0:
            return False
        suffix = path.suffix.lower()
        with open(path, "rb") as handle:
            hdr = handle.read(8)
        if suffix in (".jpg", ".jpeg"):
            return hdr[:3] == JPEG_MAGIC
        if suffix == ".png":
            return hdr[:8] == PNG_MAGIC
        return True
    except OSError:
        return False


def _audit_corrupted_images(
    manifest_df: pd.DataFrame,
    root: Path,
    full_scan: bool = False,
) -> Set[str]:
    """Identify corrupted images on disk (existing flags + null/bad JPEG/PNG headers)."""
    bad_rel: Set[str] = set()
    if "is_corrupted" in manifest_df.columns:
        flagged = manifest_df[manifest_df["is_corrupted"].astype(bool)]["file_path"].dropna().astype(str)
        bad_rel.update(flagged.str.replace("\\", "/", regex=False).tolist())

    img_df = manifest_df[manifest_df["modality"].astype(str).str.lower().isin(IMAGE_MODALITIES)]
    if full_scan:
        candidate_rel = img_df["file_path"].dropna().astype(str).unique().tolist()
    else:
        # Fast targeted header scan covering all CBIS/BUSI + suspect TCGA-AO-A12F MRI folders + zero-byte check
        suspect = img_df[
            img_df["dataset_name"].isin(["CBIS-DDSM", "Dataset_BUSI_with_GT"])
            | img_df["patient_id"].astype(str).eq("TCGA-AO-A12F")
        ]
        candidate_rel = suspect["file_path"].dropna().astype(str).unique().tolist()

    abs_paths = [(rel.replace("\\", "/"), root / rel.replace("\\", "/")) for rel in candidate_rel]

    def _check_pair(item: tuple[str, Path]) -> str | None:
        rel, p = item
        return None if _check_image_magic(p) else rel

    with ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(_check_pair, abs_paths, chunksize=128):
            if res is not None:
                bad_rel.add(res)
    return bad_rel


def _compute_preprocessing_statistics(
    valid_df: pd.DataFrame,
    train_df: pd.DataFrame,
    config: Dict[str, Any],
    root: Path,
    sample_cap_per_image_mod: int = 24,
) -> tuple[Dict[str, Any], pd.DataFrame]:
    """Compute Task 10 reproducible mean/std/min/max, dims, and label/patient counts across all 7 modalities."""
    stats_dict: Dict[str, Any] = {}
    summary_rows: List[Dict[str, Any]] = []

    # Tabular modalities (strictly fit on train split)
    tab_builders = {
        "clinical": build_clinical_dataset,
        "ehr": build_ehr_dataset,
        "genomic": build_genomic_dataset,
    }
    for mod, builder in tab_builders.items():
        tr_ds = builder(train_df, config=config, encoder=None, base_dir=root)
        all_ds = builder(valid_df, config=config, encoder=tr_ds.encoder, base_dir=root)
        x_np = all_ds.features.numpy()
        y_np = all_ds.labels.numpy()
        mod_sub = valid_df[valid_df["modality"] == mod]
        rec = {
            "modality": mod,
            "data_kind": "tabular_or_genomic",
            "tensor_shape": [int(x_np.shape[1])],
            "feature_count": int(x_np.shape[1]),
            "valid_samples": int(len(all_ds)),
            "train_samples": int(len(tr_ds)),
            "patient_count": int(mod_sub["patient_id"].nunique()),
            "label_0_count": int((y_np == 0).sum()),
            "label_1_count": int((y_np == 1).sum()),
            "global_mean": round(float(np.mean(x_np)), 6),
            "global_std": round(float(np.std(x_np)), 6),
            "global_min": round(float(np.min(x_np)), 6),
            "global_max": round(float(np.max(x_np)), 6),
        }
        stats_dict[mod] = rec
        summary_rows.append(rec)

    # Image modalities (deterministic sample statistics from preprocessed train/valid tensors)
    for mod in IMAGE_MODALITIES:
        mod_sub = valid_df[valid_df["modality"] == mod]
        tr_mod = train_df[train_df["modality"] == mod]
        ds = UnimodalImageDataset(
            manifest_df=mod_sub,
            modality=mod,
            config=config,
            base_dir=root,
            patient_sample_cap=1,
            seed=int(config.get("project", {}).get("random_seed", 42)),
            use_cache=False,
            augment=False,
        )
        n_probe = min(sample_cap_per_image_mod, len(ds))
        tensors = [ds[i]["image"].numpy() for i in range(n_probe)]
        stack = np.stack(tensors, axis=0) if tensors else np.zeros((1, 1, 224, 224), dtype=np.float32)
        y_series = mod_sub["label"].astype(int)
        rec = {
            "modality": mod,
            "data_kind": "image_2d",
            "tensor_shape": list(stack.shape[1:]),
            "feature_count": int(np.prod(stack.shape[1:])),
            "valid_samples": int(len(mod_sub)),
            "train_samples": int(len(tr_mod)),
            "patient_count": int(mod_sub["patient_id"].nunique()),
            "label_0_count": int((y_series == 0).sum()),
            "label_1_count": int((y_series == 1).sum()),
            "global_mean": round(float(np.mean(stack)), 6),
            "global_std": round(float(np.std(stack)), 6),
            "global_min": round(float(np.min(stack)), 6),
            "global_max": round(float(np.max(stack)), 6),
            "probed_tensors": int(n_probe),
        }
        stats_dict[mod] = rec
        summary_rows.append(rec)

    return stats_dict, pd.DataFrame(summary_rows)


def _run_io_and_cache_benchmark(
    valid_df: pd.DataFrame,
    config: Dict[str, Any],
    root: Path,
    batch_size: int = 16,
    num_samples: int = 32,
) -> Dict[str, Any]:
    """Benchmark real CPU/RAM/Disk-IO and raw decode vs SHA-256 disk cache vs memory LRU hit."""
    proc = psutil.Process(os.getpid())
    mem_before_mb = float(proc.memory_info().rss) / (1024.0 * 1024.0)
    busi_sub = valid_df[valid_df["modality"] == "ultrasound"].head(num_samples).reset_index(drop=True)
    if busi_sub.empty:
        busi_sub = valid_df[valid_df["modality"] == "mammography"].head(num_samples).reset_index(drop=True)

    # 1. Cold raw decode benchmark (no cache)
    cold_ds = UnimodalImageDataset(busi_sub, modality=str(busi_sub["modality"].iloc[0]), config=config, base_dir=root, use_cache=False)
    cold_loader = create_dataloader(cold_ds, batch_size=batch_size, shuffle=False, use_multimodal_collate=False)
    t0 = time.perf_counter()
    cold_batches = 0
    for _ in cold_loader:
        cold_batches += 1
    cold_elapsed = max(1e-6, time.perf_counter() - t0)

    # 2. Populate SHA-256 verified MultiTierCache then measure disk hit & memory hit
    bench_cache_dir = ensure_dir(root / "outputs" / "cache" / "phase3_bench")
    cfg_ver = compute_config_version(config.get("preprocessing", {}))
    disk_cache = MultiTierCache(memory_capacity=len(busi_sub) + 16, disk_dir=bench_cache_dir, config_version=cfg_ver, verify_checksum=True)
    for i in range(len(cold_ds)):
        rec = cold_ds.records[i]
        key = f"{cold_ds.modality}|{cold_ds.target_size[0]}x{cold_ds.target_size[1]}|{rec['file_path']}"
        arr = cold_ds[i]["image"].numpy()
        disk_cache.put_disk(key, arr)

    # Disk cache read benchmark (fresh in-memory map, verified .npy/.sha256 reads)
    disk_only_cache = MultiTierCache(memory_capacity=len(busi_sub) + 16, disk_dir=bench_cache_dir, config_version=cfg_ver, verify_checksum=True)
    keys = [
        f"{cold_ds.modality}|{cold_ds.target_size[0]}x{cold_ds.target_size[1]}|{r['file_path']}"
        for r in cold_ds.records
    ]
    t1 = time.perf_counter()
    for k in keys:
        val = disk_only_cache.get(k)
        assert val is not None
    disk_elapsed = max(1e-6, time.perf_counter() - t1)

    # Memory LRU cache hit benchmark
    t2 = time.perf_counter()
    for k in keys:
        val = disk_only_cache.get(k)
        assert val is not None
    mem_elapsed = max(1e-6, time.perf_counter() - t2)

    mem_after_mb = float(proc.memory_info().rss) / (1024.0 * 1024.0)
    n_items = len(keys)
    n_batches = max(1, cold_batches)
    return {
        "benchmark_modality": str(cold_ds.modality),
        "samples_benchmarked": n_items,
        "batch_size": batch_size,
        "raw_total_sec": round(cold_elapsed, 4),
        "raw_batch_latency_ms": round(1000.0 * cold_elapsed / n_batches, 4),
        "raw_throughput_samples_per_sec": round(n_items / cold_elapsed, 2),
        "disk_cached_total_sec": round(disk_elapsed, 4),
        "disk_cached_batch_latency_ms": round(1000.0 * disk_elapsed / n_batches, 4),
        "disk_cached_throughput_samples_per_sec": round(n_items / disk_elapsed, 2),
        "memory_cached_total_sec": round(mem_elapsed, 4),
        "memory_cached_batch_latency_ms": round(1000.0 * mem_elapsed / n_batches, 4),
        "memory_cached_throughput_samples_per_sec": round(n_items / mem_elapsed, 2),
        "disk_speedup_x": round(cold_elapsed / disk_elapsed, 2),
        "memory_speedup_x": round(cold_elapsed / mem_elapsed, 2),
        "cache_telemetry": disk_only_cache.stats(),
        "process_rss_before_mb": round(mem_before_mb, 2),
        "process_rss_mb": round(mem_after_mb, 2),
        "cpu_logical_cores": int(psutil.cpu_count(logical=True) or 1),
        "system_total_ram_gb": round(float(psutil.virtual_memory().total) / (1024.0**3), 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute Phase 3 real data engineering pipeline (no training).")
    parser.add_argument("--full-scan", action="store_true", help="Verify header magic bytes for all 477k manifest images.")
    args = parser.parse_args()

    config = load_config()
    seed = int(config.get("project", {}).get("random_seed", 42))
    set_deterministic_seed(seed=seed, deterministic_algorithms=True)
    logger = setup_logging_from_config(config, name="Phase3DataPipeline")
    root = get_project_root()

    splits_dir = ensure_dir(resolve_project_path(config["paths"]["splits_dir"]))
    tables_dir = ensure_dir(resolve_project_path(config["paths"]["tables_dir"]))
    out_dir = ensure_dir(root / "outputs" / "phase3_data")
    fig_dir = ensure_dir(root / "outputs" / "figures" / "data_diagnostics")

    manifest_path = tables_dir / "curated_master_manifest.parquet"
    logger.info("Loading master manifest from %s ...", manifest_path)
    manifest_df = pd.read_parquet(manifest_path)

    # Task 1 & 3: Audit corrupted images across CBIS + BUSI + TCGA MRI/SVS and update is_corrupted safely
    bad_rel = _audit_corrupted_images(manifest_df, root=root, full_scan=bool(args.full_scan))
    norm_paths = manifest_df["file_path"].astype(str).str.replace("\\", "/", regex=False)
    manifest_df["is_corrupted"] = norm_paths.isin(bad_rel)
    valid_df = manifest_df[~manifest_df["is_corrupted"]].copy().reset_index(drop=True)
    logger.info(
        "Integrity check complete: total_rows=%d, corrupted_excluded=%d, valid_rows=%d",
        len(manifest_df),
        int(manifest_df["is_corrupted"].sum()),
        len(valid_df),
    )

    save_json(
        {
            "generated_at": datetime.now().isoformat(),
            "full_scan": bool(args.full_scan),
            "corrupted_count": len(bad_rel),
            "corrupted_files": sorted(bad_rel),
        },
        out_dir / "corrupted_images_audit.json",
    )

    # Task 2, 4, 5, 6: Universal Patient Mapping, 7-bit Masks & Pairing Combinations
    engine = MultimodalPairingEngine(valid_df, base_dir=root)
    enriched_manifest = enrich_manifest_with_patient_masks(manifest_df, engine)
    enriched_manifest.to_parquet(manifest_path, index=False)

    # Ensure split parquets exclude any newly detected corrupted slices while keeping exact patient split IDs
    for split_name in ("train", "validation", "test"):
        sp_df = enriched_manifest[
            (~enriched_manifest["is_corrupted"].astype(bool)) & (enriched_manifest["split"] == split_name)
        ].reset_index(drop=True)
        sp_df.to_parquet(splits_dir / f"{split_name}.parquet", index=False)

    tr_pts = set(enriched_manifest[enriched_manifest["split"] == "train"]["patient_id"].astype(str))
    va_pts = set(enriched_manifest[enriched_manifest["split"] == "validation"]["patient_id"].astype(str))
    te_pts = set(enriched_manifest[enriched_manifest["split"] == "test"]["patient_id"].astype(str))
    verify_zero_patient_leakage(tr_pts, va_pts, te_pts)

    patient_df = engine.build_patient_mapping_table()
    combo_df = engine.build_combination_catalog()
    k_summary_df = engine.build_k_cardinality_summary()

    patient_df.to_parquet(tables_dir / "universal_patient_mapping.parquet", index=False)
    save_table(patient_df, tables_dir, "universal_patient_mapping", formats=("csv",))
    save_table(combo_df, tables_dir, "multimodal_pairing_combinations", formats=("csv", "md", "tex"))
    save_table(k_summary_df, tables_dir, "multimodal_k_cardinality_summary", formats=("csv", "md", "tex"))

    # Task 10: Reproducible Preprocessing Statistics across all 7 modalities
    valid_enriched = enriched_manifest[~enriched_manifest["is_corrupted"].astype(bool)].reset_index(drop=True)
    train_enriched = valid_enriched[valid_enriched["split"] == "train"].reset_index(drop=True)
    prep_stats, prep_df = _compute_preprocessing_statistics(valid_enriched, train_enriched, config=config, root=root)
    save_json({"generated_at": datetime.now().isoformat(), "modalities": prep_stats}, out_dir / "preprocessing_statistics.json")
    save_table(prep_df, tables_dir, "preprocessing_statistics_summary", formats=("csv", "md", "tex"))

    # Task 7, 8, 13, 15: Verify DataLoaders & Benchmark CPU/RAM/IO/Cache Speedup
    bench_report = _run_io_and_cache_benchmark(valid_enriched, config=config, root=root)
    bench_report["total_corrupted_images_excluded"] = int(manifest_df["is_corrupted"].sum())
    save_json(bench_report, out_dir / "performance_benchmark_report.json")

    # Task 13: Schema & Pipeline Consistency Verification
    dl_shapes: Dict[str, List[int]] = {}
    for mod in MODALITIES:
        _, loader, _ = create_modality_dataloader(
            modality=mod,
            manifest_df=valid_enriched,
            split="train",
            config=config,
            batch_size=8,
            num_workers=0,
            patient_sample_cap=1 if mod in IMAGE_MODALITIES else None,
            augment_train=True if mod in IMAGE_MODALITIES else False,
        )
        batch = next(iter(loader))
        t = batch["image"] if mod in IMAGE_MODALITIES else batch["features"]
        dl_shapes[mod] = list(t.shape)

    tab_repo = TabularAndGenomicRepository(base_dir=root, train_patient_ids=tr_pts)
    mm_factory = MultimodalTensorFactory(valid_enriched, tab_repo, base_dir=root, cache_capacity=32, config=config)
    mm_ds = MultimodalPatientDataset(mm_factory, patient_ids=sorted(tr_pts)[:4])
    mm_loader = create_dataloader(mm_ds, batch_size=2, shuffle=False, num_workers=0)
    mm_batch = next(iter(mm_loader))

    validation_audit = {
        "generated_at": datetime.now().isoformat(),
        "total_manifest_rows": int(len(enriched_manifest)),
        "valid_manifest_rows": int(len(valid_enriched)),
        "corrupted_rows_excluded": int(manifest_df["is_corrupted"].sum()),
        "unique_patients_mapped": int(len(patient_df)),
        "split_patient_counts": {"train": len(tr_pts), "validation": len(va_pts), "test": len(te_pts)},
        "zero_patient_leakage": True,
        "busi_patient_counts_by_split": (
            valid_enriched[valid_enriched["dataset_name"] == "Dataset_BUSI_with_GT"]
            .groupby("split")["patient_id"]
            .nunique()
            .to_dict()
        ),
        "sample_batch_shapes": dl_shapes,
        "multimodal_batch_mask_shape": list(mm_batch["modality_mask"].shape),
        "available_7bit_masks_unique": int(patient_df["availability_mask"].nunique()),
    }
    save_json(validation_audit, out_dir / "validation_audit_report.json")

    # Task 12 & 17: Real Data Diagnostic Charts & Research Dashboard
    clin_df, _ = load_clinical_wbcd_dataframe(root / "datasets" / "Clinical" / "data.csv")
    ehr_df = load_ehr_brca_dataframe(root / "datasets" / "EHR" / "BRCA.csv")
    fig_map = generate_data_diagnostic_figures(
        manifest_df=valid_enriched,
        patient_df=patient_df,
        combo_df=combo_df,
        k_summary_df=k_summary_df,
        clinical_df=clin_df,
        ehr_df=ehr_df,
        benchmark_report=bench_report,
        output_dir=fig_dir,
    )
    save_json({"generated_at": datetime.now().isoformat(), "figures": fig_map}, out_dir / "diagnostics_manifest.json")

    logger.info("Phase 3 data pipeline finished successfully: %d patients, %d figures.", len(patient_df), len(fig_map))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
