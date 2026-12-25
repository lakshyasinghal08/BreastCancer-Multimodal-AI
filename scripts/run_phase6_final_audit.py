"""Phase 6: Detached Efficiency Profiling (Obj 4) & Statistical Validation (Obj 1) + Master Table Sync."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.run_phase3_fusion import Baseline7ModWrapper, _build_fold_tensors
from src.calibration import TemperatureScaler
from src.evaluation import (
    ModelProfiler,
    compute_bootstrap_confidence_interval,
    compute_classification_metrics,
    delong_roc_test,
    mcnemar_test,
)
from src.models import (
    BreastCancerMultimodalFusionNetwork,
    ClinicalDiagnosticMLP,
    EHRExpertMLP,
    GenomicExpertNetwork,
    GenomicMicroarrayEncoder,
    HistopathologyClassifier,
    MRIClassifier,
    MammographyClassifier,
    TCGAEHREncoder,
    UltrasoundClassifier,
    Unified7ModalityFusionNet,
)
from src.utils.config import load_config
from src.utils.export import save_table
from src.utils.logging import setup_logging_from_config
from src.utils.paths import ensure_dir, resolve_project_path
from src.utils.reproducibility import set_deterministic_seed


def run_phase6_profiling(exp_root: Path, eval_dir: Path) -> pd.DataFrame:
    """Profile detached encoders and final_proposed_7mod.pt cleanly without 14.11M GSE45827 bloat."""
    mm_dir = exp_root / "multimodal"
    final_ckpt = mm_dir / "final_proposed_7mod.pt"
    pay = torch.load(final_ckpt, map_location="cpu", weights_only=False)
    ehr_dim = int(pay["ehr_in_features"])
    rna_dim = int(pay["rna_in_features"])

    concat_net = Baseline7ModWrapper("concat", ehr_in_features=ehr_dim, rna_in_features=rna_dim)
    late_net = Baseline7ModWrapper("late_fusion", ehr_in_features=ehr_dim, rna_in_features=rna_dim)
    final_net = Unified7ModalityFusionNet(
        d_embed=128,
        attn_dim=64,
        dropout=0.25,
        modality_dropout_prob=0.25,
        ehr_in_features=ehr_dim,
        rna_in_features=rna_dim,
    )
    final_net.load_state_dict(pay["model_state_dict"], strict=True)
    # Programmatic confirmation: 14.11M GSE45827 encoder is NOT part of final_proposed_7mod
    assert not hasattr(final_net, "expert_manager") or final_net.expert_manager is None

    # Profile a detached dual-modal 2-slot network cleanly
    class _DualWrap(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rna = GenomicMicroarrayEncoder(in_features=331, d_embed=128)
            self.fusion = BreastCancerMultimodalFusionNetwork(
                d_embed=128, num_heads=4, num_layers=2, d_ff=256, num_modalities=2, load_pretrained_experts=False
            )

        def forward(self, mri_tok: torch.Tensor, rna_x: torch.Tensor, mask2: torch.Tensor) -> Any:
            return self.fusion.forward_from_latent(torch.stack([mri_tok, self.rna(rna_x)], dim=1), mask2)

    class _Fusion7Wrap(nn.Module):
        def __init__(self, inner: nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, tok7: torch.Tensor, m7: torch.Tensor, r_ehr: torch.Tensor, r_rna: torch.Tensor) -> Any:
            return self.inner(tok7, m7, task_type="t_stage", raw_ehr=r_ehr, raw_rna=r_rna)

    gpu_status = "CUDA Active" if torch.cuda.is_available() else "N/A (CPU-only host)"
    d_tok7 = torch.randn(1, 7, 128)
    d_mask7 = torch.tensor([[False, False, True, True, False, True, True]], dtype=torch.bool)
    d_ehr = torch.randn(1, ehr_dim)
    d_rna = torch.randn(1, rna_dim)

    targets: List[Tuple[str, str, nn.Module, Tuple[Any, ...]]] = [
        ("Unimodal", "Mammography (CBIS-DDSM CNN)", MammographyClassifier(in_channels=1, d_embed=128), (torch.randn(1, 1, 224, 224),)),
        ("Unimodal", "Ultrasound (BUSI CNN)", UltrasoundClassifier(in_channels=1, d_embed=128), (torch.randn(1, 1, 224, 224),)),
        ("Unimodal", "Histopathology (IDC/SVS CNN)", HistopathologyClassifier(in_channels=3, d_embed=128), (torch.randn(1, 3, 224, 224),)),
        ("Unimodal", "MRI (TCGA CNN)", MRIClassifier(in_channels=1, d_embed=128), (torch.randn(1, 1, 224, 224),)),
        ("Unimodal", "Clinical (WBCD-30 MLP)", ClinicalDiagnosticMLP(in_features=30, d_embed=128), (torch.randn(1, 30),)),
        ("Unimodal", "EHR (BRCA-33 MLP)", EHRExpertMLP(in_features=33, d_embed=128), (torch.randn(1, 33),)),
        ("Unimodal", "Genomic (GSE45827-54675 Isolated)", GenomicExpertNetwork(in_features=54675, latent_dim=128), (torch.randn(1, 54675),)),
        ("Unimodal", "Genomic (TCGA RNA_CNV-331)", GenomicMicroarrayEncoder(in_features=331, d_embed=128), (torch.randn(1, 331),)),
        ("Unimodal", f"Genomic (TCGA RNA_CNV-PCA{rna_dim})", GenomicMicroarrayEncoder(in_features=rna_dim, d_embed=128), (torch.randn(1, rna_dim),)),
        ("Unimodal", f"EHR (TCGA Adapter-{ehr_dim})", TCGAEHREncoder(in_features=ehr_dim, d_embed=128), (torch.randn(1, ehr_dim),)),
        ("Dual-Modal", "Dual MRI+RNA_CNV (Detached)", _DualWrap(), (torch.randn(1, 128), torch.randn(1, 331), torch.ones(1, 2, dtype=torch.bool))),
        ("Multimodal", "Exp 2: ConcatFusionNet (7-Mod)", _Fusion7Wrap(concat_net), (d_tok7, d_mask7, d_ehr, d_rna)),
        ("Multimodal", "Exp 3: LateFusionEnsemble (7-Mod)", _Fusion7Wrap(late_net), (d_tok7, d_mask7, d_ehr, d_rna)),
        ("Multimodal", f"Exp 4: Final Proposed 7-Mod (final_proposed_7mod.pt, rna={rna_dim})", _Fusion7Wrap(final_net), (d_tok7, d_mask7, d_ehr, d_rna)),
    ]

    rows: List[Dict[str, Any]] = []
    for family, name, mod, dummy_args in targets:
        mod.eval()
        p_info = ModelProfiler.count_parameters(mod)
        fl_info = ModelProfiler.profile_macs_flops(mod, *dummy_args)
        lat_info = ModelProfiler.benchmark_latency(lambda m=mod, x=dummy_args: m(*x), warmup_runs=5, measure_runs=25)
        rows.append(
            {
                "family": family,
                "component": name,
                "total_parameters": int(p_info["total_parameters"]),
                "params_m": round(p_info["total_parameters"] / 1e6, 4),
                "weight_mb": p_info["weight_memory_mb"],
                "total_macs": int(fl_info["total_macs"]),
                "mflops": fl_info["mflops"],
                "gflops": fl_info["gflops"],
                "cpu_mean_ms": lat_info["mean_ms"],
                "cpu_p95_ms": lat_info["p95_ms"],
                "gpu_latency_ms": gpu_status,
            }
        )

    df_prof = pd.DataFrame(rows)
    save_table(df_prof, eval_dir, "efficiency_profiling", formats=("csv",))
    return df_prof


def run_phase6_statistics(exp_root: Path, eval_dir: Path, seed: int = 42) -> pd.DataFrame:
    """Compute 95% bootstrap CIs (AUC, Acc, F1), DeLong ROC test & McNemar test on OOF folds."""
    mm_dir = exp_root / "multimodal"
    cache_dir = exp_root / "phase2_embeddings"

    # Reconstruct exact 5-fold OOF predictions from saved Phase 3 checkpoints
    sample_pay = torch.load(mm_dir / "proposed_folds" / "fold_0_model.pt", map_location="cpu", weights_only=False)
    use_pca16 = str(sample_pay.get("rna_representation", "pca_16")) == "pca_16"
    fold_data = [_build_fold_tensors(cache_dir / f"tcga_fold_{f}_embeddings.pt", use_pca16=use_pca16) for f in range(5)]
    y_all = fold_data[0]["y"].numpy()
    pids = fold_data[0]["patient_id"]
    pid_to_idx = {str(p): i for i, p in enumerate(pids)}
    n_tot = len(y_all)

    oof_preds: Dict[str, np.ndarray] = {}
    for key, sub_name in (("proposed_7mod", "proposed_folds"), ("concat", "concat_baseline"), ("late_fusion", "late_fusion")):
        arr = np.zeros(n_tot, dtype=np.float64)
        for f in range(5):
            fd = fold_data[f]
            pay = torch.load(mm_dir / sub_name / f"fold_{f}_model.pt", map_location="cpu", weights_only=False)
            ehr_d, rna_d = int(pay["ehr_in_features"]), int(pay["rna_in_features"])
            net: nn.Module = (
                Unified7ModalityFusionNet(128, 64, 0.25, 0.25, ehr_d, rna_d)
                if key == "proposed_7mod"
                else Baseline7ModWrapper(key, ehr_d, rna_d, 128, 0.25)
            )
            net.load_state_dict(pay["model_state_dict"], strict=True)
            net.eval()
            te_t = torch.from_numpy(fd["test_idx"])
            with torch.no_grad():
                out = net(fd["tokens_7"][te_t], fd["mask_7"][te_t], task_type="t_stage", raw_ehr=fd["raw_ehr"][te_t], raw_rna=fd["raw_rna"][te_t])
                arr[fd["test_idx"]] = F.softmax(out["logits"], dim=-1)[:, 1].numpy()
        oof_preds[key] = arr

    p_prop = oof_preds["proposed_7mod"]
    _, auc_lo, auc_hi = compute_bootstrap_confidence_interval(
        y_all, p_prop, lambda yt, yp: compute_classification_metrics(yt, yp)["roc_auc"], n_resamples=1000, seed=seed
    )
    _, acc_lo, acc_hi = compute_bootstrap_confidence_interval(
        y_all, p_prop, lambda yt, yp: compute_classification_metrics(yt, yp)["accuracy"], n_resamples=1000, seed=seed
    )
    _, f1_lo, f1_hi = compute_bootstrap_confidence_interval(
        y_all, p_prop, lambda yt, yp: compute_classification_metrics(yt, yp)["f1_score"], n_resamples=1000, seed=seed
    )

    comparators: List[Tuple[str, np.ndarray, np.ndarray]] = [
        ("Exp 2: ConcatFusionNet (7-Mod)", np.arange(n_tot), oof_preds["concat"]),
        ("Exp 3: LateFusionEnsemble (7-Mod)", np.arange(n_tot), oof_preds["late_fusion"]),
    ]

    for p_dir in sorted((exp_root / "dual_modal").iterdir()):
        pq = p_dir / "oof_predictions.parquet"
        if pq.exists():
            df_d = pd.read_parquet(pq)
            idx = np.asarray([pid_to_idx[str(p)] for p in df_d["patient_id"]], dtype=int)
            comparators.append((f"Dual: {p_dir.name}", idx, df_d["prob_pos"].to_numpy(dtype=np.float64)))

    for uni_name in ("tcga_mri", "tcga_svs", "tcga_rna_cnv_331", "tcga_ehr_33"):
        pq = exp_root / "unimodal" / uni_name / "oof_predictions.parquet"
        if pq.exists():
            df_u = pd.read_parquet(pq)
            idx = np.asarray([pid_to_idx[str(p)] for p in df_u["patient_id"]], dtype=int)
            comparators.append((f"Unimodal: {uni_name}", idx, df_u["prob_pos"].to_numpy(dtype=np.float64)))

    rows: List[Dict[str, Any]] = []
    for comp_name, idx, comp_p in comparators:
        dl = delong_roc_test(y_all[idx], p_prop[idx], comp_p)
        mc = mcnemar_test(y_all[idx], (p_prop[idx] >= 0.5).astype(int), (comp_p >= 0.5).astype(int))
        rows.append(
            {
                "comparison": f"Proposed Final 7-Mod vs {comp_name}",
                "n_paired": int(len(idx)),
                "auc_proposed": round(dl["auc_a"], 4),
                "proposed_auc_95ci": f"[{auc_lo:.4f}, {auc_hi:.4f}]",
                "proposed_acc_95ci": f"[{acc_lo:.4f}, {acc_hi:.4f}]",
                "proposed_f1_95ci": f"[{f1_lo:.4f}, {f1_hi:.4f}]",
                "auc_comparator": round(dl["auc_b"], 4),
                "delta_auc": round(dl["delta_auc"], 4),
                "delong_z": round(dl["z_stat"], 4),
                "delong_p_value": round(dl["p_value"], 6),
                "mcnemar_chi2": round(mc["chi2"], 4),
                "mcnemar_p_value": round(mc["p_value"], 6),
                "n10_proposed_only_correct": int(mc["n10"]),
                "n01_comparator_only_correct": int(mc["n01"]),
            }
        )

    stat_df = pd.DataFrame(rows)
    save_table(stat_df, eval_dir, "statistical_validation", formats=("csv",))
    _ = TemperatureScaler  # calibration parity reference
    return stat_df


def sync_master_results_table(exp_root: Path) -> pd.DataFrame:
    """Ensure master_results_table.csv reflects exact current Part A + Part B + Phase 3 Part C metrics."""
    uni_df = pd.read_csv(exp_root / "unimodal" / "unimodal_summary.csv")
    dual_df = pd.read_csv(exp_root / "dual_modal" / "dual_modal_summary.csv")
    mm_df = pd.read_csv(exp_root / "multimodal" / "multimodal_comparison.csv")

    part_c_rows: List[Dict[str, Any]] = []
    ckpt_map = {
        "concat": "outputs/final_experiments/multimodal/concat_baseline/best_model.pt",
        "late_fusion": "outputs/final_experiments/multimodal/late_fusion/best_model.pt",
        "proposed_7mod": "outputs/final_experiments/multimodal/final_proposed_7mod.pt",
    }
    for _, r in mm_df.iterrows():
        part_c_rows.append(
            {
                "track": "Part C (Unified 7-Mod 5-Fold CV)",
                "model_id": str(r["arch"]),
                "display_name": f"{r['model']} ({r['rna_representation']})",
                "cohort": "TCGA-BRCA Paired (n=122, real k=2..4)",
                "n_eval": 122,
                "evaluation_protocol": "5-Fold Patient-Disjoint CV (T1 vs T2+)",
                "accuracy": r["oof_accuracy"],
                "f1_score": r["oof_f1"],
                "roc_auc": r["oof_roc_auc"],
                "pr_auc": r["oof_pr_auc"],
                "brier_score": r["oof_brier_raw"],
                "ece": r["oof_ece_raw"],
                "total_parameters": int(r["total_parameters"]),
                "weight_memory_mb": float(r["weight_memory_mb"]),
                "checkpoint_path": ckpt_map[str(r["arch"])],
                "cv_roc_auc_mean_sd": f"{r['cv_roc_auc_mean']:.4f} ± {r['cv_roc_auc_sd']:.4f}",
                "cv_f1_mean_sd": f"{r['cv_f1_mean']:.4f} ± {r['cv_f1_sd']:.4f}",
                "ece_temp_scaled": r["oof_ece_temp_scaled"],
                "brier_temp_scaled": r["oof_brier_temp_scaled"],
            }
        )
    master_df = pd.concat([uni_df, dual_df, pd.DataFrame(part_c_rows)], ignore_index=True, sort=False)
    save_table(master_df, exp_root, "master_results_table", formats=("csv", "md"))
    return master_df


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Execute Phase 6 profiling & statistical validation.")
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args(argv)

    config = load_config(args.config)
    setup_logging_from_config(config)
    seed = int(config.get("project", {}).get("random_seed", 42))
    set_deterministic_seed(seed=seed, deterministic_algorithms=True)

    exp_root = resolve_project_path("outputs/final_experiments")
    eval_dir = ensure_dir(exp_root / "evaluation")

    run_phase6_profiling(exp_root, eval_dir)
    run_phase6_statistics(exp_root, eval_dir, seed=seed)
    sync_master_results_table(exp_root)
    print("PHASE 6 PROFILING, STATISTICAL VALIDATION & MASTER TABLE SYNC COMPLETED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
