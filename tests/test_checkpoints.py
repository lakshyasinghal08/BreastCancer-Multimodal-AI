"""Tests for checkpoint discovery and integrity verification."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch.nn as nn

from src.training.checkpoints import CheckpointManager, discover_checkpoints
from src.utils.exceptions import CheckpointError
from src.utils.paths import resolve_project_path


class TestCheckpointDiscovery(unittest.TestCase):
    """Verify checkpoint cataloging, SHA-256 verification, and tamper detection."""

    def test_discover_existing_checkpoints(self) -> None:
        models_dir = resolve_project_path("outputs/models")
        search_dir = models_dir if models_dir.exists() else resolve_project_path("outputs/checkpoints/phase3")
        if search_dir.exists():
            found = discover_checkpoints(search_dir)
            self.assertGreater(len(found), 0)
            formats = {entry["format"] for entry in found}
            self.assertTrue("pt" in formats or "onnx" in formats)

    def test_checkpoint_save_and_tamper_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr = CheckpointManager(checkpoint_dir=tmp, experiment_name="unit_test")
            linear = nn.Linear(4, 2)
            ckpt_path = mgr.save_checkpoint(model=linear, epoch=1, is_best=True)
            self.assertTrue(ckpt_path.exists())

            restored = mgr.load_checkpoint(ckpt_path, nn.Linear(4, 2), verify_checksum=True)
            self.assertEqual(restored["epoch"], 1)

            # Corrupt checkpoint bytes and verify SHA-256 tamper detection triggers CheckpointError
            Path(ckpt_path).write_bytes(b"corrupted_bytes")
            with self.assertRaises(CheckpointError):
                mgr.load_checkpoint(ckpt_path, nn.Linear(4, 2), verify_checksum=True)


if __name__ == "__main__":
    unittest.main()
