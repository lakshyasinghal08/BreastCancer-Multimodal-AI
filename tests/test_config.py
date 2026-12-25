"""Tests for YAML configuration loading and validation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.utils.config import load_config, load_yaml_file, require_keys
from src.utils.exceptions import ConfigurationError


class TestConfigurationSystem(unittest.TestCase):
    """Verify loading, merging, and validation of YAML configs."""

    def test_load_default_merged_config(self) -> None:
        cfg = load_config()
        require_keys(
            cfg,
            [
                "project.name",
                "project.random_seed",
                "paths.datasets_dir",
                "modalities",
                "experts.clinical.in_features",
                "fusion.d_embed",
                "training.epochs",
                "deployment.backend",
            ],
        )
        self.assertEqual(len(cfg["modalities"]), 7)
        self.assertEqual(cfg["project"]["random_seed"], 42)

    def test_missing_config_raises_configuration_error(self) -> None:
        with self.assertRaises(ConfigurationError):
            load_yaml_file("configs/nonexistent_config.yaml")

    def test_missing_required_key_raises_configuration_error(self) -> None:
        with self.assertRaises(ConfigurationError):
            require_keys({"project": {}}, ["project.missing_field"])

    def test_invalid_yaml_syntax_raises_configuration_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.yaml"
            bad.write_text("project: [unclosed", encoding="utf-8")
            with self.assertRaises(ConfigurationError):
                load_yaml_file(bad)


if __name__ == "__main__":
    unittest.main()
