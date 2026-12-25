"""Validate repository folder layout, package imports, YAML configs, paths, and splits."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data.splits import verify_zero_patient_leakage
from src.training.checkpoints import discover_checkpoints
from src.utils.config import load_config, require_keys
from src.utils.logging import setup_logging_from_config
from src.utils.paths import get_project_root, resolve_project_path


def main() -> int:
    config = load_config()
    require_keys(
        config,
        [
            "project.name",
            "project.random_seed",
            "paths.datasets_dir",
            "paths.outputs_dir",
            "modalities",
            "experts.clinical.in_features",
            "fusion.d_embed",
            "training.epochs",
            "deployment.backend",
        ],
    )
    logger = setup_logging_from_config(config, name="RepoValidator")
    root = get_project_root()
    logger.info("Validated YAML configs and root path: %s", root)

    modules = [
        "src",
        "src.utils",
        "src.discovery",
        "src.validation",
        "src.data",
        "src.preprocessing",
        "src.datasets",
        "src.models",
        "src.models.clinical",
        "src.models.ehr",
        "src.models.genomic",
        "src.models.mammography",
        "src.models.ultrasound",
        "src.models.mri",
        "src.models.histopathology",
        "src.models.fusion",
        "src.training",
        "src.evaluation",
        "src.calibration",
        "src.explainability",
        "src.deployment",
        "src.visualization",
    ]
    for mod in modules:
        importlib.import_module(mod)
    logger.info("Successfully imported %d src packages.", len(modules))

    models_dir = resolve_project_path(config["paths"]["models_dir"])
    ckpt_search_dir = models_dir if models_dir.exists() else resolve_project_path(config["paths"]["checkpoints_dir"]) / "phase3"
    checkpoints = discover_checkpoints(ckpt_search_dir)
    logger.info("Discovered %d checkpoint/model files in %s.", len(checkpoints), ckpt_search_dir)

    splits_dir = resolve_project_path(config["paths"]["splits_dir"])
    tr_json = splits_dir / "train_split_70_15_15.json"
    va_json = splits_dir / "val_split_70_15_15.json"
    te_json = splits_dir / "test_split_70_15_15.json"
    if tr_json.exists() and va_json.exists() and te_json.exists():
        tr = json.loads(tr_json.read_text(encoding="utf-8"))["patient_ids"]
        va = json.loads(va_json.read_text(encoding="utf-8"))["patient_ids"]
        te = json.loads(te_json.read_text(encoding="utf-8"))["patient_ids"]
        verify_zero_patient_leakage(tr, va, te)
        logger.info("Verified zero patient leakage across splits (%d / %d / %d).", len(tr), len(va), len(te))

    print("REPOSITORY VALIDATION PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
