"""Tests for patient-level split logic and zero-leakage validation."""

from __future__ import annotations

import json
import unittest

import pandas as pd

from src.data.splits import (
    generate_kfold_manifest,
    load_split_manifest,
    stratified_patient_split,
    verify_zero_patient_leakage,
)
from src.utils.exceptions import ValidationError
from src.utils.paths import resolve_project_path


class TestSplitValidation(unittest.TestCase):
    """Verify stratified patient splitting and existing split zero-leakage guarantees."""

    def test_stratified_patient_split_disjoint(self) -> None:
        rows = [
            {"patient_id": f"P_{i}", "dataset_name": "CBIS-DDSM", "diagnosis_label": i % 2}
            for i in range(40)
        ]
        df = pd.DataFrame(rows)
        tr, va, te = stratified_patient_split(df, 0.70, 0.15, 0.15, seed=42)
        self.assertEqual(len(tr) + len(va) + len(te), 40)
        verify_zero_patient_leakage(tr, va, te)

    def test_leakage_detection_raises(self) -> None:
        with self.assertRaises(ValidationError):
            verify_zero_patient_leakage(["P1", "P2"], ["P2", "P3"], ["P4"])

    def test_kfold_manifest_zero_overlap(self) -> None:
        rows = [
            {"patient_id": f"P_{i}", "dataset_name": "Clinical", "diagnosis_label": i % 2}
            for i in range(25)
        ]
        manifest = generate_kfold_manifest(pd.DataFrame(rows), n_splits=5, seed=42)
        self.assertEqual(len(manifest), 5)
        for fold_info in manifest.values():
            self.assertEqual(fold_info["patient_overlap"], 0)

    def test_existing_project_splits_have_zero_leakage(self) -> None:
        splits_dir = resolve_project_path("outputs/splits")
        tr_json = splits_dir / "train_split_70_15_15.json"
        va_json = splits_dir / "val_split_70_15_15.json"
        te_json = splits_dir / "test_split_70_15_15.json"
        if tr_json.exists() and va_json.exists() and te_json.exists():
            tr = json.loads(tr_json.read_text(encoding="utf-8"))["patient_ids"]
            va = json.loads(va_json.read_text(encoding="utf-8"))["patient_ids"]
            te = json.loads(te_json.read_text(encoding="utf-8"))["patient_ids"]
            verify_zero_patient_leakage(tr, va, te)

    def test_load_existing_parquet_split_schema(self) -> None:
        test_pq = resolve_project_path("outputs/splits/test.parquet")
        if test_pq.exists():
            df = load_split_manifest(test_pq)
            self.assertIn("patient_id", df.columns)
            self.assertGreater(len(df), 0)


if __name__ == "__main__":
    unittest.main()
