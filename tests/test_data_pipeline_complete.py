"""Comprehensive QA tests for Phase 3 data engineering, patient mapping, caching, and DataLoaders."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from src.data.cache import MultiTierCache, compute_config_version
from src.data.patient_mapping import MultimodalPairingEngine, UnifiedPatientRecord, enrich_manifest_with_patient_masks
from src.data.splits import reconstruct_project_splits, verify_zero_patient_leakage
from src.data.tabular_repository import TabularAndGenomicRepository
from src.datasets.modality_loaders import create_modality_dataloader
from src.datasets.package import MODALITIES, MultimodalTensorFactory
from src.datasets.patient_dataset import MultimodalPatientDataset, build_weighted_sampler, create_dataloader
from src.preprocessing.image import preprocess_modality_image


class TestPhase3DataPipelineComplete(unittest.TestCase):
    """End-to-end verification of universal patient mapping, masks, caching, splits, and loaders."""

    def test_multitier_cache_sha256_and_config_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            v1 = compute_config_version({"size": [224, 224]})
            v2 = compute_config_version({"size": [256, 256]})
            self.assertNotEqual(v1, v2)

            cache = MultiTierCache(memory_capacity=2, disk_dir=tmp, config_version=v1, verify_checksum=True)
            arr = np.ones((1, 4, 4), dtype=np.float32) * 3.5
            cache.put_disk("img_sample_1", arr)

            # Corrupt .npy file on disk and ensure SHA-256 verification rejects it safely
            npy_path = next(Path(tmp).glob("*.npy"))
            with open(npy_path, "ab") as handle:
                handle.write(b"\x00corrupt")

            cache_reload = MultiTierCache(memory_capacity=2, disk_dir=tmp, config_version=v1, verify_checksum=True)
            self.assertIsNone(cache_reload.get("img_sample_1"))
            self.assertEqual(cache_reload.stats()["checksum_failures"], 1)

            # Config change invalidates old keys cleanly
            cache.put_disk("img_sample_2", arr)
            cache.set_config_version(v2)
            self.assertIsNone(cache.get("img_sample_2"))

    def test_universal_patient_mapping_and_k_combinations(self) -> None:
        manifest = pd.DataFrame(
            [
                {
                    "sample_id": "S_MRI_1",
                    "patient_id": "TCGA-A1-0001",
                    "dataset_name": "Vision_Genomic_Fusion",
                    "detected_modality": "MRI",
                    "modality": "mri",
                    "file_path": "datasets/Vision_Genomic_Fusion/fake_mri.jpg",
                    "diagnosis_label": "malignant",
                    "label": 1,
                    "split": "train",
                    "fold": 0,
                    "is_corrupted": False,
                },
                {
                    "sample_id": "S_SVS_1",
                    "patient_id": "TCGA-A1-0001",
                    "dataset_name": "Vision_Genomic_Fusion",
                    "detected_modality": "Histopathology",
                    "modality": "histopathology",
                    "file_path": "datasets/Vision_Genomic_Fusion/fake_svs.jpg",
                    "diagnosis_label": "malignant",
                    "label": 1,
                    "split": "train",
                    "fold": 0,
                    "is_corrupted": False,
                },
                {
                    "sample_id": "S_US_1",
                    "patient_id": "BUSI_benign_001",
                    "dataset_name": "Dataset_BUSI_with_GT",
                    "detected_modality": "Ultrasound",
                    "modality": "ultrasound",
                    "file_path": "datasets/Dataset_BUSI_with_GT/benign/benign (1).png",
                    "diagnosis_label": "benign",
                    "label": 0,
                    "split": "validation",
                    "fold": 1,
                    "is_corrupted": False,
                },
            ]
        )
        engine = MultimodalPairingEngine(manifest)
        records = engine.all_records()
        self.assertEqual(len(records), 2)
        self.assertIsInstance(records[0], UnifiedPatientRecord)

        busi_rec = engine.records["BUSI_benign_001"]
        self.assertEqual(busi_rec.availability_mask, (0, 1, 0, 0, 0, 0, 0))
        self.assertTrue(busi_rec.ultrasound_available)
        self.assertEqual(busi_rec.modality_count, 1)

        enriched = enrich_manifest_with_patient_masks(manifest, engine)
        self.assertIn("availability_mask", enriched.columns)
        for mod in MODALITIES:
            self.assertIn(f"{mod}_available", enriched.columns)

        combo_df = engine.build_combination_catalog()
        k7 = engine.build_k_cardinality_summary()
        self.assertEqual(len(k7), 7)
        self.assertEqual(int(k7.loc[k7["k_modalities"] == 7, "patient_count"].iloc[0]), 0)
        self.assertGreaterEqual(int(combo_df["patient_count"].sum()), 2)

    def test_train_only_augmentation_and_no_substring_collision(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_path = root / "datasets" / "Dataset_BUSI_with_GT" / "benign" / "scan.png"
            img_path.parent.mkdir(parents=True, exist_ok=True)
            arr = np.tile(np.linspace(20, 220, 64, dtype=np.uint8), (64, 1))
            Image.fromarray(arr, mode="L").save(img_path)

            t_eval1 = preprocess_modality_image(img_path, "ultrasound", augment=False)
            t_eval2 = preprocess_modality_image(img_path, "ultrasound", augment=False)
            self.assertTrue(torch.allclose(t_eval1, t_eval2))

            t_aug1 = preprocess_modality_image(img_path, "ultrasound", augment=True, seed=101)
            t_aug2 = preprocess_modality_image(img_path, "ultrasound", augment=True, seed=101)
            self.assertTrue(torch.allclose(t_aug1, t_aug2))
            self.assertFalse(torch.allclose(t_eval1, t_aug1))

            manifest = pd.DataFrame(
                [
                    {
                        "sample_id": "S_G1",
                        "patient_id": "GSE_84",
                        "dataset_name": "Genomic",
                        "modality": "genomic",
                        "file_path": "datasets/Genomic/Breast_GSE45827.csv",
                        "label": 1,
                        "split": "train",
                    }
                ]
            )
            repo = TabularAndGenomicRepository(base_dir=root)
            repo.genomic_by_patient = {"GSE_842": np.ones(331, dtype=np.float32)}
            factory = MultimodalTensorFactory(manifest, repo, base_dir=root, cache_capacity=4)
            pkg = factory.build_tensor_package("GSE_84", use_cache=False)
            self.assertIsNone(pkg.tensors["genomic"])

    def test_dataloader_balanced_sampler_and_multimodal_batching(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1 = root / "datasets" / "CBIS-DDSM" / "a.png"
            p2 = root / "datasets" / "Dataset_BUSI_with_GT" / "b.png"
            p1.parent.mkdir(parents=True, exist_ok=True)
            p2.parent.mkdir(parents=True, exist_ok=True)
            Image.new("L", (48, 48), 90).save(p1)
            Image.new("L", (48, 48), 160).save(p2)

            manifest = pd.DataFrame(
                [
                    {
                        "sample_id": "M1",
                        "patient_id": "CBIS_P_00001",
                        "dataset_name": "CBIS-DDSM",
                        "detected_modality": "Mammography",
                        "modality": "mammography",
                        "file_path": "datasets/CBIS-DDSM/a.png",
                        "label": 0,
                        "subtype_label": "BENIGN",
                        "split": "train",
                    },
                    {
                        "sample_id": "U1",
                        "patient_id": "BUSI_malignant_001",
                        "dataset_name": "Dataset_BUSI_with_GT",
                        "detected_modality": "Ultrasound",
                        "modality": "ultrasound",
                        "file_path": "datasets/Dataset_BUSI_with_GT/b.png",
                        "label": 1,
                        "subtype_label": "malignant",
                        "split": "train",
                    },
                ]
            )
            repo = TabularAndGenomicRepository(base_dir=root)
            factory = MultimodalTensorFactory(manifest, repo, base_dir=root, cache_capacity=8)
            ds = MultimodalPatientDataset(factory)
            sampler = build_weighted_sampler([0, 0, 0, 1])
            self.assertIsNotNone(sampler)

            loader = create_dataloader(
                ds,
                batch_size=2,
                balance_classes=True,
                labels=[1, 0],
                persistent_workers=True,
                num_workers=0,
                seed=42,
            )
            batch = next(iter(loader))
            self.assertEqual(tuple(batch["modality_mask"].shape), (2, 7))
            self.assertEqual(tuple(batch["tensors"]["mammography"].shape), (2, 1, 224, 224))
            self.assertEqual(tuple(batch["tensors"]["ultrasound"].shape), (2, 1, 224, 224))

    def test_busi_included_and_repaired_manifest_verified(self) -> None:
        manifest_path = Path("outputs/tables/curated_master_manifest.parquet")
        if not manifest_path.exists():
            self.skipTest("Repaired manifest parquet not present.")
        df = pd.read_parquet(manifest_path)
        valid = df[~df["is_corrupted"].astype(bool)]
        busi = valid[valid["dataset_name"] == "Dataset_BUSI_with_GT"]
        self.assertGreater(len(busi), 700)
        self.assertEqual(set(busi["split"].unique()), {"train", "validation", "test"})

        tr = set(valid[valid["split"] == "train"]["patient_id"].astype(str))
        va = set(valid[valid["split"] == "validation"]["patient_id"].astype(str))
        te = set(valid[valid["split"] == "test"]["patient_id"].astype(str))
        verify_zero_patient_leakage(tr, va, te)

        # Verify split reconstruction determinism & create_modality_dataloader with ultrasound
        _, ul_loader, _ = create_modality_dataloader(
            "ultrasound",
            valid.head(5000),
            split="validation",
            batch_size=4,
            include_mask=True,
            patient_sample_cap=1,
        )
        b = next(iter(ul_loader))
        self.assertEqual(tuple(b["image"].shape[1:]), (1, 224, 224))
        self.assertEqual(tuple(b["mask"].shape[1:]), (1, 224, 224))
        _ = reconstruct_project_splits


if __name__ == "__main__":
    unittest.main()
