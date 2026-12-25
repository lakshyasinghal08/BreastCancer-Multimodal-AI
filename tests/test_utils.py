"""Tests for shared logging, reproducibility, caching, and export utilities."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data.cache import MultiTierCache
from src.utils.export import compute_sha256, save_json, save_table
from src.utils.logging import setup_logging
from src.utils.reproducibility import get_device, set_deterministic_seed


class TestSharedUtilities(unittest.TestCase):
    """Verify rotating logging, seeding, hashing, caching, and OpenXML exports."""

    def test_set_seed_and_device(self) -> None:
        set_deterministic_seed(42)
        dev = get_device("cpu")
        self.assertEqual(dev.type, "cpu")

    def test_rotating_logger_creates_log_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            logger = setup_logging(
                name="TestLoggerUnique",
                log_dir=tmp,
                log_filename="test_run.log",
                console=False,
            )
            logger.info("Structured log verification message.")
            for handler in list(logger.handlers):
                handler.close()
                logger.removeHandler(handler)
            self.assertTrue((Path(tmp) / "test_run.log").exists())

    def test_table_and_json_export_plus_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            df = pd.DataFrame({"metric": ["roc_auc", "ece"], "value": [0.95, 0.04]})
            exported = save_table(df, tmp, "sample_metrics", formats=("csv", "xlsx", "md", "tex"))
            for ext in ("csv", "xlsx", "md", "tex"):
                self.assertTrue(exported[ext].exists())
                self.assertGreater(exported[ext].stat().st_size, 0)

            jpath = save_json({"ok": True}, Path(tmp) / "meta.json")
            self.assertEqual(len(compute_sha256(jpath)), 64)

    def test_multitier_cache_hit_and_miss(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = MultiTierCache(memory_capacity=2, disk_dir=tmp)
            self.assertIsNone(cache.get("absent"))
            cache.put_memory("k1", [1, 2, 3])
            self.assertEqual(cache.get("k1"), [1, 2, 3])
            self.assertEqual(cache.stats()["memory_hits"], 1)


if __name__ == "__main__":
    unittest.main()
