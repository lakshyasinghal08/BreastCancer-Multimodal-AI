"""Unit tests for Phase 5 multimodal baselines, Modality Dropout, FLOPs profiling, and ultrasound noise."""

from __future__ import annotations

import unittest

import torch

from src.evaluation.profiler import ModelProfiler
from src.evaluation.robustness import apply_ultrasound_noise
from src.evaluation.xai_faithfulness import evaluate_modality_faithfulness
from src.explainability import (
    GradCAMPlusPlus,
    compute_mc_dropout_uncertainty,
    compute_permutation_shap,
    find_target_vision_layer,
)
from src.models.fusion import (
    BreastCancerMultimodalFusionNetwork,
    ConcatFusionNet,
    FrozenExpertManager,
    LateFusionEnsemble,
    Unified7ModalityFusionNet,
    apply_modality_dropout,
)
from src.utils.exceptions import ValidationError
from src.utils.paths import resolve_project_path


class TestPhase5MultimodalBaselines(unittest.TestCase):
    """Validate fusion baselines, modality dropout, Phase 3 expert loading, MACs/FLOPs, and noise."""

    def test_modality_dropout_preserves_at_least_one_active(self) -> None:
        torch.manual_seed(0)
        mask = torch.ones((32, 4), dtype=torch.bool)
        for _ in range(10):
            dropped = apply_modality_dropout(mask, drop_prob=0.95, training=True)
            self.assertTrue((dropped.sum(dim=1) >= 1).all())

        eval_mask = apply_modality_dropout(mask, drop_prob=0.95, training=False)
        self.assertTrue(torch.equal(mask, eval_mask))

    def test_concat_and_late_fusion_forward_shapes(self) -> None:
        tokens = torch.randn(6, 4, 128)
        mask = torch.tensor(
            [
                [True, True, True, True],
                [False, True, False, True],
                [True, True, False, True],
                [False, True, True, True],
                [False, True, False, False],
                [False, False, False, True],
            ],
            dtype=torch.bool,
        )
        concat_net = ConcatFusionNet(num_modalities=4, d_embed=128)
        out_c = concat_net.forward_from_latent(tokens, mask)
        self.assertEqual(tuple(out_c["logits"].shape), (6, 2))
        self.assertTrue(torch.allclose(out_c["probabilities"].sum(dim=-1), torch.ones(6), atol=1e-5))

        late_net = LateFusionEnsemble(num_modalities=4, d_embed=128)
        out_l = late_net.forward_from_latent(tokens, mask)
        self.assertEqual(tuple(out_l["logits"].shape), (6, 2))
        self.assertTrue(torch.allclose(out_l["probabilities"].sum(dim=-1), torch.ones(6), atol=1e-5))
        self.assertTrue(torch.allclose(out_l["confidence_weights"].sum(dim=-1), torch.ones(6), atol=1e-5))

    def test_frozen_expert_manager_phase3_and_rna_cnv_routing(self) -> None:
        ckpt_dir = resolve_project_path("outputs/checkpoints/phase3")
        load_ckpt = ckpt_dir.exists()
        mgr = FrozenExpertManager(
            models_dir=ckpt_dir,
            load_pretrained=load_ckpt,
            freeze=True,
            ehr_in_features=33,
            rna_cnv_in_features=331,
        )
        batch = {
            "mri": torch.randn(2, 1, 224, 224),
            "ehr": torch.randn(2, 33),
            "rna_cnv": torch.randn(2, 331),
        }
        mask = torch.tensor(
            [
                [False, False, False, True, False, True, True],
                [False, False, False, True, False, False, True],
            ],
            dtype=torch.bool,
        )
        tokens, _ = mgr(batch, mask)
        self.assertEqual(tuple(tokens.shape), (2, 7, 128))
        self.assertTrue(torch.equal(tokens[:, 0, :], torch.zeros(2, 128)))
        self.assertGreater(float(tokens[:, 6, :].abs().sum().item()), 0.0)

        tcga_mgr = FrozenExpertManager(
            models_dir=ckpt_dir,
            load_pretrained=False,
            freeze=True,
            ehr_in_features=33,
            rna_cnv_in_features=331,
            active_modalities=("histopathology", "mri", "ehr", "rna_cnv"),
        )
        self.assertNotIn("genomic", tcga_mgr.experts)

    def test_model_profiler_macs_flops(self) -> None:
        net = BreastCancerMultimodalFusionNetwork(num_modalities=4, load_pretrained_experts=False)

        class _LatentAdapter(torch.nn.Module):
            def __init__(self, inner: BreastCancerMultimodalFusionNetwork) -> None:
                super().__init__()
                self.inner = inner

            def forward(self, t: torch.Tensor, mk: torch.Tensor):
                return self.inner.forward_from_latent(t, mk)

        stats = ModelProfiler.profile_macs_flops(
            _LatentAdapter(net), torch.randn(1, 4, 128), torch.ones(1, 4, dtype=torch.bool)
        )
        self.assertGreater(stats["total_macs"], 0.0)
        self.assertAlmostEqual(stats["total_flops"], 2.0 * stats["total_macs"], places=2)

    def test_ultrasound_noise_perturbations(self) -> None:
        clean = torch.zeros(2, 1, 32, 32)
        for ntype, lvl in (("gaussian", 0.1), ("salt_pepper", 0.05), ("speckle", 0.2)):
            noisy = apply_ultrasound_noise(clean, noise_type=ntype, level=lvl, seed=42)
            self.assertEqual(tuple(noisy.shape), tuple(clean.shape))
            self.assertGreaterEqual(float(noisy.min().item()), -1.0001)
            self.assertLessEqual(float(noisy.max().item()), 1.0001)

        with self.assertRaises(ValidationError):
            apply_ultrasound_noise(clean, noise_type="gaussian", level=-0.1)
        with self.assertRaises(ValidationError):
            apply_ultrasound_noise(clean, noise_type="unknown", level=0.1)

    def test_gradcam_plusplus_shap_and_mc_dropout(self) -> None:
        from src.models.ultrasound import UltrasoundClassifier

        net = UltrasoundClassifier(in_channels=1, d_embed=128)
        gcam_pp = GradCAMPlusPlus(net, find_target_vision_layer(net))
        try:
            hm = gcam_pp.generate(torch.randn(1, 1, 64, 64), target_index=1)
        finally:
            gcam_pp.close()
        self.assertEqual(hm.shape, (64, 64))
        self.assertGreaterEqual(float(hm.min()), 0.0)
        self.assertLessEqual(float(hm.max()), 1.0001)

        linear_tab = torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.ReLU(), torch.nn.Dropout(0.3), torch.nn.Linear(8, 2))
        x = torch.randn(3, 6)
        bg = torch.randn(10, 6)
        shap_vals = compute_permutation_shap(
            lambda inp: torch.softmax(linear_tab(inp), dim=-1)[:, 1], x, bg, n_permutations=8, seed=42
        )
        self.assertEqual(shap_vals.shape, (3, 6))

        mc = compute_mc_dropout_uncertainty(
            lambda: torch.softmax(linear_tab(x), dim=-1)[:, 1].numpy(),
            model=linear_tab,
            n_passes=8,
            seed=42,
        )
        self.assertEqual(mc["mc_std"].shape, (3,))
        self.assertTrue((mc["mc_std"] >= 0.0).all())

    def test_xai_faithfulness_and_detached_expert_manager(self) -> None:
        net = BreastCancerMultimodalFusionNetwork(num_modalities=4, load_pretrained_experts=False)
        self.assertIsNone(net.expert_manager)
        p_info = ModelProfiler.count_parameters(net)
        self.assertLess(p_info["total_parameters"], 500_000)

        toks = torch.randn(4, 4, 128)
        base_m = torch.tensor([[True, True, True, True], [True, True, False, True], [False, True, True, True], [False, False, True, True]])

        def _pred(m: torch.Tensor):
            out = net.forward_from_latent(toks, m)
            p = torch.softmax(out["logits"], dim=-1)[:, 1].detach().numpy()
            w = out["confidence_weights"].detach().numpy()
            return p, w

        res = evaluate_modality_faithfulness(_pred, base_m, ("svs", "mri", "ehr", "rna_cnv"))
        self.assertEqual(len(res["rows"]), 4)
        self.assertEqual(len(res["summary"]), 2)
        self.assertGreaterEqual(res["summary"][0]["mean_abs_delta_p"], 0.0)

    def test_unified_7mod_masked_gated_attention_and_three_heads(self) -> None:
        torch.manual_seed(42)
        net = Unified7ModalityFusionNet(d_embed=128, ehr_in_features=32, rna_in_features=16, modality_dropout_prob=0.25)
        tokens_7 = torch.randn(4, 7, 128)
        mask_7 = torch.tensor(
            [
                [False, False, True, True, False, True, True],
                [False, False, True, True, False, False, True],
                [True, False, False, False, False, False, False],
                [False, False, False, False, False, True, False],
            ],
            dtype=torch.bool,
        )
        net.eval()
        for t_type in ("t_stage", "diagnosis", "survival"):
            out = net(tokens_7, mask_7, task_type=t_type, raw_ehr=torch.randn(4, 32), raw_rna=torch.randn(4, 16))
            self.assertEqual(tuple(out["logits"].shape), (4, 2))
            w = out["confidence_weights"]
            self.assertTrue(torch.allclose(w[~mask_7], torch.zeros_like(w[~mask_7]), atol=0.0))
            self.assertTrue(torch.allclose(w.sum(dim=-1), torch.ones(4), atol=1e-5))


if __name__ == "__main__":
    unittest.main()
