"""Automated QA tests for Phase 4 unimodal backbones, EMA/accum trainer, CV, exports & hooks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.deployment.exporter import export_and_verify_expert
from src.explainability.hooks import ExplainabilityHookManager
from src.models import build_unimodal_expert
from src.models.vision import SUPPORTED_VISION_BACKBONES, ConfigurableVisionClassifier
from src.training.cross_validation import run_tabular_kfold_cv
from src.training.pretraining_audit import run_pretraining_modality_audit
from src.training.unimodal_trainer import UnimodalTrainer
from src.utils.config import load_config


class _TinyVisionDictDataset(Dataset):
    """Deterministic image batch dataset matching UnimodalImageDataset keys."""

    def __init__(self, n: int = 12, in_channels: int = 1) -> None:
        rng = np.random.RandomState(42)
        self.x = torch.tensor(rng.randn(n, in_channels, 64, 64).astype(np.float32))
        self.y = torch.tensor([i % 2 for i in range(n)], dtype=torch.long)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int) -> dict[str, object]:
        return {
            "image": self.x[idx],
            "label": self.y[idx],
            "patient_id": f"P_{idx:03d}",
            "sample_id": f"S_{idx:03d}",
        }


class TestPhase4UnimodalPipeline(unittest.TestCase):
    """Verify configurable vision backbones, upgraded trainer, exports, hooks, audit, and CV."""

    def test_all_seven_vision_backbones_forward_and_cam_hooks(self) -> None:
        x = torch.randn(2, 1, 64, 64)
        for backbone in SUPPORTED_VISION_BACKBONES:
            model = ConfigurableVisionClassifier(backbone=backbone, in_channels=1, d_embed=64, name="TestVis")
            logits, embed = model(x)
            self.assertEqual(tuple(logits.shape), (2, 2), msg=backbone)
            self.assertEqual(tuple(embed.shape), (2, 64), msg=backbone)

            hooks = ExplainabilityHookManager(model)
            self.assertTrue(hooks.attach(), msg=f"Hook attach failed for {backbone}")
            x_grad = hooks.prepare_input_attribution(x)
            out_logits, _ = model(x_grad)
            out_logits[:, 1].sum().backward()
            self.assertIn("target", hooks.activations, msg=f"No forward activation for {backbone}")
            self.assertIn("target", hooks.gradients, msg=f"No backward gradient for {backbone}")
            hooks.detach()

    def test_trainer_ema_grad_accum_multicheckpoints_and_torchscript_parity(self) -> None:
        cfg = load_config()
        cfg = {
            **cfg,
            "unimodal_training": {
                **cfg.get("unimodal_training", {}),
                "use_ema": True,
                "use_tensorboard": True,
                "gradient_accumulation_steps": 2,
                "modalities": {
                    **cfg.get("unimodal_training", {}).get("modalities", {}),
                    "mammography": {"epochs": 2, "lr": 1e-3, "batch_size": 4, "patience": 3, "monitor_metric": "roc_auc"},
                },
            },
            "experts": {
                **cfg.get("experts", {}),
                "mammography": {"architecture": "ConfigurableVisionClassifier", "backbone": "resnet", "in_channels": 1, "d_embed": 64},
            },
        }
        ds = _TinyVisionDictDataset(n=8, in_channels=1)
        tr_loader = DataLoader(ds, batch_size=4, shuffle=True)
        va_loader = DataLoader(ds, batch_size=4, shuffle=False)
        model = build_unimodal_expert("mammography", cfg)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "ckpt"
            cfg["paths"] = {**cfg.get("paths", {}), "experiments_dir": str(Path(tmp) / "exp")}
            trainer = UnimodalTrainer(
                modality="mammography",
                model=model,
                config=cfg,
                device=torch.device("cpu"),
                checkpoint_dir=ckpt_dir,
            )
            res = trainer.fit(tr_loader, va_loader, resume=False)
            self.assertEqual(len(res["history"]), 2)
            for fname in (
                "best_model.pt",
                "best_accuracy.pt",
                "best_roc_auc.pt",
                "best_f1.pt",
                "final_model.pt",
                "model_ema.pt",
                "latest_checkpoint.pt",
            ):
                self.assertTrue((ckpt_dir / fname).exists(), msg=f"Missing {fname}")
            self.assertTrue((Path(res["tensorboard_dir"]) / "scalars.jsonl").exists())
            self.assertTrue(Path(res["experiment_summary"]).exists())

            exp_report = export_and_verify_expert(
                modality="mammography",
                model=model,
                config=cfg,
                export_dir=ckpt_dir,
                tolerance=1e-4,
                export_torchscript=True,
                export_onnx=True,
            )
            self.assertTrue(exp_report["torchscript"]["parity_passed"])
            self.assertTrue((ckpt_dir / "model_torchscript.pt").exists())

    def test_pretraining_audit_and_tabular_cv_on_manifest(self) -> None:
        manifest_path = Path("outputs/tables/curated_master_manifest.parquet")
        if not manifest_path.exists():
            self.skipTest("curated_master_manifest.parquet not found.")
        df = pd.read_parquet(manifest_path)
        valid = df[~df["is_corrupted"].astype(bool)].copy()

        with tempfile.TemporaryDirectory() as tmp:
            audit = run_pretraining_modality_audit(df, output_dir=tmp)
            self.assertTrue(audit["zero_patient_leakage"])
            self.assertEqual(len(audit["modalities"]), 7)
            self.assertTrue((Path(tmp) / "modality_pretraining_audit.csv").exists())

            cfg = load_config()
            folds, summary = run_tabular_kfold_cv("clinical", valid, cfg, n_folds=5, max_epochs=2)
            self.assertEqual(len(folds), 5)
            self.assertGreater(summary["roc_auc_mean"], 0.70)


if __name__ == "__main__":
    unittest.main()
