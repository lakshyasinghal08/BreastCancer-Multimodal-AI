"""Automated Quality Assurance tests for Phase 2 data validation, splits, and loaders."""

from __future__ import annotations

import json
import unittest

import numpy as np
import pandas as pd
import torch

from src.data.splits import (
    build_patient_split_frame,
    load_split_manifest,
    reconstruct_project_splits,
    verify_zero_patient_leakage,
)
from src.datasets.modality_loaders import create_modality_dataloader
from src.preprocessing.tabular import TabularFeatureEncoder
from src.utils.config import load_config
from src.utils.exceptions import ValidationError
from src.utils.paths import resolve_project_path


class TestPhase2DataPipeline(unittest.TestCase):
    """Validate reconstructed splits, preprocessing correctness, and all 7 modality DataLoaders."""

    def test_reconstruct_splits_rejects_null_patient_ids(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "sample_id": "S1",
                    "patient_id": None,
                    "dataset_name": "Dataset_BUSI_with_GT",
                    "detected_modality": "Ultrasound",
                    "label": 0,
                    "subtype_label": "benign",
                }
            ]
        )
        with self.assertRaises(ValidationError):
            build_patient_split_frame(df)

    def test_reconstruct_splits_deterministic_and_zero_leakage(self) -> None:
        rows = []
        for idx in range(30):
            rows.append(
                {
                    "sample_id": f"BUSI_S_{idx}",
                    "patient_id": f"BUSI_benign_{idx:03d}",
                    "dataset_name": "Dataset_BUSI_with_GT",
                    "detected_modality": "Ultrasound",
                    "label": idx % 2,
                    "subtype_label": "benign" if idx % 2 == 0 else "malignant",
                }
            )
        for idx in range(20):
            rows.append(
                {
                    "sample_id": f"CBIS_S_{idx}",
                    "patient_id": f"CBIS_P_{idx % 10:05d}",
                    "dataset_name": "CBIS-DDSM",
                    "detected_modality": "Mammography",
                    "label": (idx % 10) % 2,
                    "subtype_label": "MALIGNANT" if (idx % 10) % 2 else "BENIGN",
                }
            )
        df = pd.DataFrame(rows)
        res1 = reconstruct_project_splits(df, seed=42)
        res2 = reconstruct_project_splits(df, seed=42)
        self.assertEqual(res1["train_patients"], res2["train_patients"])
        self.assertEqual(res1["val_patients"], res2["val_patients"])
        self.assertEqual(res1["test_patients"], res2["test_patients"])
        verify_zero_patient_leakage(res1["train_patients"], res1["val_patients"], res1["test_patients"])

    def test_tabular_encoder_zero_leakage_fit_transform(self) -> None:
        train_df = pd.DataFrame(
            {
                "num1": [10.0, 20.0, np.nan, 30.0],
                "const_col": [5.0, 5.0, 5.0, 5.0],
                "cat1": ["Stage I", "Stage II", None, "Stage I"],
            }
        )
        test_df = pd.DataFrame(
            {
                "num1": [1000.0, np.nan],
                "const_col": [999.0, 999.0],
                "cat1": ["Stage IV", "Stage I"],
            }
        )
        enc = TabularFeatureEncoder(
            name="qa_test",
            numeric_cols=["num1", "const_col"],
            categorical_cols=["cat1"],
            add_missing_indicators=True,
            variance_threshold=1e-6,
        ).fit(train_df)

        self.assertEqual(enc.kept_numeric_cols, ["num1"])
        self.assertIsNotNone(enc.medians)
        self.assertAlmostEqual(float(enc.medians[0]), 20.0, places=4)
        out = enc.transform(test_df)
        self.assertEqual(out.dtype, np.float32)
        self.assertFalse(np.isnan(out).any())
        self.assertEqual(out.shape[0], 2)

    def test_repaired_manifests_include_ultrasound_and_no_leakage(self) -> None:
        splits_dir = resolve_project_path("outputs/splits")
        train_pq = splits_dir / "train.parquet"
        val_pq = splits_dir / "validation.parquet"
        test_pq = splits_dir / "test.parquet"
        if not (train_pq.exists() and val_pq.exists() and test_pq.exists()):
            self.skipTest("Reconstructed split parquet files not present yet.")

        df_tr = load_split_manifest(train_pq)
        df_va = load_split_manifest(val_pq)
        df_te = load_split_manifest(test_pq)

        verify_zero_patient_leakage(
            set(df_tr["patient_id"]),
            set(df_va["patient_id"]),
            set(df_te["patient_id"]),
        )
        for name, df_sp in (("train", df_tr), ("validation", df_va), ("test", df_te)):
            mods = set(df_sp["modality"].astype(str).str.lower().unique())
            self.assertIn("ultrasound", mods, f"Ultrasound missing from {name} split!")
            self.assertIn("mammography", mods, f"Mammography missing from {name} split!")
            self.assertIn("histopathology", mods)
            self.assertIn("mri", mods)
            self.assertIn("clinical", mods)
            self.assertIn("ehr", mods)
            self.assertIn("genomic", mods)

        # Ensure Clinical and Histopathology ID 8913 remain distinct namespaced entities
        all_pids = set(df_tr["patient_id"]) | set(df_va["patient_id"]) | set(df_te["patient_id"])
        self.assertIn("CLIN_8913", all_pids)
        self.assertIn("HISTO_8913", all_pids)

        # Ensure corrupted CBIS mammogram was excluded cleanly
        all_paths = set(df_tr["file_path"]) | set(df_va["file_path"]) | set(df_te["file_path"])
        self.assertFalse(
            any("Mass-Training_P_01565_RIGHT_MLO_FULL_PRE.png" in p for p in all_paths),
            "Corrupted mammogram must not appear in split manifests.",
        )

    def test_all_seven_modality_dataloaders_produce_valid_batches(self) -> None:
        splits_dir = resolve_project_path("outputs/splits")
        train_pq = splits_dir / "train.parquet"
        test_pq = splits_dir / "test.parquet"
        if not (train_pq.exists() and test_pq.exists()):
            self.skipTest("Reconstructed split parquet files not present yet.")

        cfg = load_config()
        # Sample <= 8 rows per modality to test every real DataLoader quickly end-to-end
        df_tr = load_split_manifest(train_pq)
        df_te = load_split_manifest(test_pq)
        tr_sub = pd.concat([g.head(8) for _, g in df_tr.groupby("modality")], ignore_index=True)
        te_sub = pd.concat([g.head(4) for _, g in df_te.groupby("modality")], ignore_index=True)

        # Image modalities
        for mod, exp_shape in (
            ("mammography", (1, 224, 224)),
            ("ultrasound", (1, 224, 224)),
            ("mri", (1, 224, 224)),
            ("histopathology", (3, 224, 224)),
        ):
            _, loader, _ = create_modality_dataloader(
                modality=mod, manifest_df=tr_sub, split=None, config=cfg, batch_size=4, shuffle=False
            )
            batch = next(iter(loader))
            imgs = batch["image"]
            self.assertEqual(tuple(imgs.shape[1:]), exp_shape)
            self.assertEqual(imgs.dtype, torch.float32)
            self.assertTrue(torch.isfinite(imgs).all())
            if mod == "ultrasound":
                self.assertIn("mask", batch)
                self.assertEqual(tuple(batch["mask"].shape[1:]), (1, 224, 224))

        # Tabular modalities (fit strictly on train slice, transform test slice)
        for mod in ("clinical", "ehr", "genomic"):
            _, tr_loader, fitted_enc = create_modality_dataloader(
                modality=mod, manifest_df=tr_sub, split=None, config=cfg, batch_size=4, shuffle=False
            )
            _, te_loader, _ = create_modality_dataloader(
                modality=mod,
                manifest_df=te_sub,
                split=None,
                config=cfg,
                encoder=fitted_enc,
                batch_size=4,
                shuffle=False,
            )
            tr_batch = next(iter(tr_loader))
            te_batch = next(iter(te_loader))
            self.assertEqual(tr_batch["features"].shape[1], te_batch["features"].shape[1])
            self.assertTrue(torch.isfinite(tr_batch["features"]).all())
            self.assertTrue(torch.isfinite(te_batch["features"]).all())

        # Check metadata file matches existence
        meta_path = resolve_project_path("outputs/reports/phase2_preprocessing_metadata.json")
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["fit_scope"], "train_split_only")
            self.assertFalse(meta["augmentation_applied"])


if __name__ == "__main__":
    unittest.main()
