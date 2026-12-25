"""Tests for portable path resolution without hardcoded drive letters."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from src.utils.exceptions import DatasetError
from src.utils.paths import get_project_root, resolve_dataset_path, resolve_project_path


class TestPathUtilities(unittest.TestCase):
    """Verify cross-platform path resolution and environment variable overrides."""

    def test_project_root_exists_and_has_src(self) -> None:
        root = get_project_root()
        self.assertTrue((root / "src").is_dir())
        self.assertTrue((root / "configs").is_dir())

    def test_resolve_project_path_relative(self) -> None:
        resolved = resolve_project_path("configs/default.yaml")
        self.assertTrue(resolved.exists())

    def test_resolve_dataset_path_strips_legacy_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "datasets" / "Clinical" / "data.csv"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("id,diagnosis\n1,B\n", encoding="utf-8")

            legacy = "D:/OldMachine/BreastCancer-Multimodal-AI/datasets/Clinical/data.csv"
            resolved = resolve_dataset_path(legacy, base_dir=root, must_exist=True)
            self.assertEqual(resolved, target.resolve())

    def test_resolve_dataset_path_missing_raises(self) -> None:
        with self.assertRaises(DatasetError):
            resolve_dataset_path("missing/file.png", must_exist=True)

    def test_env_var_project_root_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            old = os.environ.get("BCA_BASE_DIR")
            os.environ["BCA_BASE_DIR"] = tmp
            try:
                self.assertEqual(get_project_root(), Path(tmp).resolve())
            finally:
                if old is None:
                    os.environ.pop("BCA_BASE_DIR", None)
                else:
                    os.environ["BCA_BASE_DIR"] = old


if __name__ == "__main__":
    unittest.main()
