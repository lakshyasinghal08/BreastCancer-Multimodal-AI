"""Unit and integration tests for Phase 3 unimodal experts, trainer, checkpoints, and evaluation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.models import build_unimodal_expert
from src.training.unimodal_trainer import (
    UnimodalTrainer,
    apply_seeded_weight_init,
    evaluate_unimodal_expert,
    load_unimodal_checkpoint,
)
from src.utils.config import load_config


class _TinyTabDataset(Dataset):
    def __init__(self, n: int, d: int, seed: int) -> None:
        rng = np.random.RandomState(seed)
        y = np.array([i % 2 for i in range(n)], dtype=np.int64)
        x = rng.normal(loc=0.0, scale=1.0, size=(n, d)).astype(np.float32)
        x[y == 1] += 1.5
        self.x = torch.tensor(x)
        self.y = torch.tensor(y)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> dict:
        return {
            "features": self.x[idx],
            "label": self.y[idx],
            "patient_id": f"P_{idx:03d}",
            "sample_id": f"S_{idx:03d}",
            "subtype_label": "M" if int(self.y[idx]) == 1 else "B",
        }


class TestPhase3Experts(unittest.TestCase):
    """Validate all 7 expert architectures, trainer resume/checkpointing, and test evaluation."""

    def test_all_seven_unimodal_experts_forward_and_extract_features(self) -> None:
        cfg = load_config()
        specs = [
            ("clinical", (2, 30), None),
            ("ehr", (2, 33), 33),
            ("genomic", (2, 128), 128),
            ("mammography", (2, 1, 64, 64), None),
            ("ultrasound", (2, 1, 64, 64), None),
            ("mri", (2, 1, 64, 64), None),
            ("histopathology", (2, 3, 64, 64), None),
        ]
        for mod, shape, in_feat in specs:
            model = build_unimodal_expert(mod, cfg, in_features=in_feat)
            x = torch.randn(*shape)
            out = model(x)
            logits = out[0] if isinstance(out, tuple) else out
            feat = model.extract_features(x)  # type: ignore[operator]
            self.assertEqual(tuple(logits.shape), (2, 2))
            self.assertEqual(tuple(feat.shape), (2, 128))
            self.assertTrue(torch.isfinite(logits).all())

    def test_trainer_checkpoint_resume_and_evaluation(self) -> None:
        cfg = load_config()
        cfg["unimodal_training"]["modalities"]["clinical"]["epochs"] = 2
        tr_loader = DataLoader(_TinyTabDataset(24, 30, seed=1), batch_size=8, shuffle=True)
        va_loader = DataLoader(_TinyTabDataset(12, 30, seed=2), batch_size=8, shuffle=False)
        te_loader = DataLoader(_TinyTabDataset(12, 30, seed=3), batch_size=8, shuffle=False)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "ckpt"
            eval_dir = Path(tmp) / "eval"
            model = build_unimodal_expert("clinical", cfg)
            apply_seeded_weight_init(model, seed=42)

            trainer = UnimodalTrainer(
                modality="clinical",
                model=model,
                config=cfg,
                device=torch.device("cpu"),
                checkpoint_dir=ckpt_dir,
                in_features=30,
            )
            res = trainer.fit(tr_loader, va_loader, resume=False)
            self.assertTrue((ckpt_dir / "best_model.pt").exists())
            self.assertTrue((ckpt_dir / "final_model.pt").exists())
            self.assertTrue((ckpt_dir / "optimizer_state.pt").exists())
            self.assertTrue((ckpt_dir / "scheduler_state.pt").exists())
            self.assertTrue((ckpt_dir / "config_snapshot.json").exists())

            # External loading + SHA verification
            loaded_model, payload = load_unimodal_checkpoint(res["best_checkpoint"], config=cfg)
            self.assertEqual(payload["config"]["modality"], "clinical")
            with torch.no_grad():
                logits, _ = loaded_model(torch.zeros(2, 30))
            self.assertEqual(tuple(logits.shape), (2, 2))

            # Resume for epoch 3 cleanly
            cfg["unimodal_training"]["modalities"]["clinical"]["epochs"] = 3
            trainer2 = UnimodalTrainer(
                modality="clinical",
                model=build_unimodal_expert("clinical", cfg),
                config=cfg,
                device=torch.device("cpu"),
                checkpoint_dir=ckpt_dir,
                in_features=30,
            )
            res2 = trainer2.fit(tr_loader, va_loader, resume=True)
            self.assertEqual(len(res2["history"]), 1)
            self.assertEqual(res2["history"][0]["epoch"], 3)

            # Evaluation, probability preservation, and error analysis
            ev = evaluate_unimodal_expert(
                modality="clinical",
                checkpoint_path=res["best_checkpoint"],
                test_loader=te_loader,
                config=cfg,
                device=torch.device("cpu"),
                output_dir=eval_dir,
            )
            self.assertTrue((eval_dir / "test_predictions.parquet").exists())
            self.assertTrue((eval_dir / "misclassified_samples.csv").exists())
            self.assertGreaterEqual(ev["sample_metrics"]["roc_auc"], 0.0)
            self.assertLessEqual(ev["sample_metrics"]["roc_auc"], 1.0)


if __name__ == "__main__":
    unittest.main()
