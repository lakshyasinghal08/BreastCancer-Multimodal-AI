"""Production FastAPI inference service wired strictly to real PyTorch checkpoints."""

from __future__ import annotations

import base64
import gc
import io
import json
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from src.calibration import TemperatureScaler
from src.data.splits import verify_zero_patient_leakage
from src.explainability import (
    GradCAM,
    GradCAMPlusPlus,
    compute_mc_dropout_uncertainty,
    compute_permutation_shap,
    find_target_vision_layer,
)
from src.models import (
    ClinicalDiagnosticMLP,
    EHRExpertMLP,
    HistopathologyClassifier,
    MammographyClassifier,
    MRIClassifier,
    UltrasoundClassifier,
    Unified7ModalityFusionNet,
)
from src.preprocessing.image import preprocess_modality_image
from src.preprocessing.tabular import (
    TabularFeatureEncoder,
    load_clinical_wbcd_dataframe,
    load_ehr_brca_dataframe,
)
from src.utils.config import load_config
from src.utils.paths import resolve_project_path
from src.utils.reproducibility import get_device

from ..core.config import get_settings
from ..core.exceptions import (
    MammoSenseAPIError,
    ModelInferenceError,
    PayloadValidationError,
    ResourceNotFoundError,
)
from ..core.logging import get_logger
from ..core.startup import ensure_ephemeral_runtime_dirs
from ..schemas import (
    BenchmarksResponse,
    FeatureAttribution,
    GradCAMOverlay,
    HealthResponse,
    ModalityBreakdownItem,
    ModelEntry,
    ModelsResponse,
    PredictResponse,
    PresetCaseResponse,
    PresetFileDescriptor,
    SplitVerificationSummary,
    TabularAttributionBundle,
)
from ..utils.validators import (
    opt_float,
    opt_int,
    parse_and_validate_tabular_payload,
    sanitize_records,
    sanitize_value,
    validate_image_upload,
    validate_task_type,
)
from .runtime_artifacts import load_cloud_preset, load_tabular_runtime_artifacts

logger = get_logger("mammosense.inference")

CLINICAL_DISCLAIMER = (
    "Research decision-support prototype only — not a replacement for certified "
    "radiologists or pathologists."
)

MODALITY_META: Tuple[Tuple[int, str, str, str], ...] = (
    (0, "mammography", "Mammography (CBIS-DDSM)", "image"),
    (1, "ultrasound", "Ultrasound (BUSI)", "image"),
    (2, "histopathology", "Histopathology (IDC / TCGA SVS)", "image"),
    (3, "mri", "Breast MRI (TCGA)", "image"),
    (4, "clinical", "Clinical Biomarkers (WBCD-30)", "tabular"),
    (5, "ehr", "EHR Clinical Record (BRCA-33 / TCGA-30)", "tabular"),
    (6, "rna_cnv", "Genomic RNA_CNV (TCGA PCA-16)", "tabular"),
)

EHR_NUM_COLS: Tuple[str, ...] = ("Age", "Protein1", "Protein2", "Protein3", "Protein4")
EHR_CAT_COLS: Tuple[str, ...] = (
    "Gender",
    "Tumour_Stage",
    "Histology",
    "ER status",
    "PR status",
    "HER2 status",
    "Surgery_type",
)


_JET_STOPS = np.array([0.0, 0.125, 0.375, 0.625, 0.875, 1.0], dtype=np.float32)
_JET_RGB = np.array(
    [
        [0.0, 0.0, 128.0],
        [0.0, 0.0, 255.0],
        [0.0, 255.0, 255.0],
        [255.0, 255.0, 0.0],
        [255.0, 0.0, 0.0],
        [128.0, 0.0, 0.0],
    ],
    dtype=np.float32,
)
_IDX_256 = np.linspace(0.0, 1.0, 256, dtype=np.float32)
_JET_LUT = np.stack([np.interp(_IDX_256, _JET_STOPS, _JET_RGB[:, ch]) for ch in range(3)], axis=-1).astype(np.uint8)


_VisionExpertType = Union[
    MammographyClassifier,
    UltrasoundClassifier,
    HistopathologyClassifier,
    MRIClassifier,
]


def _count_model_params(model: nn.Module) -> int:
    return sum(int(p.numel()) for p in model.parameters())


def _coerce_numeric_row(df_slice: pd.DataFrame) -> np.ndarray:
    cols_arr = [
        np.nan_to_num(
            np.asarray(pd.to_numeric(df_slice.iloc[:1, idx], errors="coerce"), dtype=np.float32),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        for idx in range(df_slice.shape[1])
    ]
    return np.stack(cols_arr, axis=1).astype(np.float32)


def _render_png_base64(arr_rgb_or_gray: np.ndarray, heatmap: Optional[np.ndarray] = None) -> str:
    base = np.asarray(arr_rgb_or_gray, dtype=np.float32)
    if base.ndim == 2:
        rgb = np.stack([base, base, base], axis=-1)
    else:
        rgb = base[..., :3]
    rgb = np.clip(rgb, 0.0, 1.0) * 255.0
    if heatmap is not None:
        hm = np.clip(np.asarray(heatmap, dtype=np.float32), 0.0, 1.0)
        if hm.shape[:2] != rgb.shape[:2]:
            hm_u8 = np.asarray((hm * 255.0), dtype=np.uint8)
            hm_img = Image.fromarray(hm_u8, mode="L").resize(
                (int(rgb.shape[1]), int(rgb.shape[0])),
                Image.Resampling.BILINEAR,
            )
            hm = np.asarray(hm_img, dtype=np.float32) / 255.0
        idx = np.clip(np.round(hm * 255.0).astype(np.int32), 0, 255)
        jet_rgb = _JET_LUT[idx].astype(np.float32)
        rgb = 0.55 * rgb + 0.45 * jet_rgb
    rgb_u8 = np.asarray(np.clip(rgb, 0.0, 255.0), dtype=np.uint8)
    pil_out = Image.fromarray(rgb_u8, mode="RGB").resize(
        (360, 360),
        Image.Resampling.BILINEAR,
    )
    buf = io.BytesIO()
    pil_out.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class CDSSInferenceService:
    """Thread-safe singleton wrapping verified PyTorch models, scalers, Grad-CAM, and SHAP."""

    def __init__(self) -> None:
        self._infer_lock = threading.Lock()
        self.settings = get_settings()
        self.config = load_config()
        self.device = get_device(self.settings.device)
        self.exp_root = resolve_project_path(self.settings.experiments_dir)
        self.artifacts_dir = resolve_project_path(self.settings.artifacts_dir)
        self.ckpt_path = self.exp_root / self.settings.checkpoint_rel
        self._cached_health: Optional[HealthResponse] = None
        self._cached_models: Optional[ModelsResponse] = None
        self._cached_benchmarks: Optional[BenchmarksResponse] = None
        self.model_ready: bool = False
        self.startup_error: Optional[str] = None
        self.core_params: int = 0
        self.detached_total_params: int = 0
        self.ckpt_timestamp: str = datetime.now(timezone.utc).isoformat()
        self.payload: Dict[str, Any] = {}
        self.tcga_splits = pd.DataFrame()
        self._datasets_available: bool = False

        try:
            self._initialize_runtime()
            self.model_ready = True
            logger.info(
                "MammoSense inference service ready on device=%s (core_params=%d, detached_total=%d).",
                self.device,
                self.core_params,
                self.detached_total_params,
            )
        except Exception as exc:
            self.model_ready = False
            self.startup_error = f"{type(exc).__name__}: {exc}"
            logger.error("Inference service initialized in degraded mode (model_ready=False): %s", self.startup_error)

    def _initialize_runtime(self) -> None:
        ensure_ephemeral_runtime_dirs()
        if self.device.type == "cpu":
            try:
                torch.set_num_threads(1)
            except Exception:
                pass
        if not self.ckpt_path.is_file() or self.ckpt_path.stat().st_size == 0:
            raise FileNotFoundError(f"Final multimodal checkpoint not found or empty: {self.ckpt_path}")

        self.ckpt_stat = self.ckpt_path.stat()
        self.ckpt_timestamp = datetime.fromtimestamp(self.ckpt_stat.st_mtime, tz=timezone.utc).isoformat()
        self.payload = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)

        self.ehr_in_features = int(self.payload["ehr_in_features"])
        self.rna_in_features = int(self.payload["rna_in_features"])
        self.t_stage_temperature = float(self.payload.get("temperature", 1.0))
        self.pca_mean = self.payload["pca_mean"].float().cpu().numpy()
        self.pca_components = self.payload["pca_components"].float().cpu().numpy()

        # Core Unified 7-Modality model (strictly excludes 14.11M GSE45827)
        self.fusion_model = Unified7ModalityFusionNet(
            d_embed=128,
            attn_dim=64,
            dropout=0.25,
            modality_dropout_prob=0.25,
            ehr_in_features=self.ehr_in_features,
            rna_in_features=self.rna_in_features,
        )
        self.fusion_model.load_state_dict(self.payload["model_state_dict"], strict=True)
        self.fusion_model.to(self.device)
        self.fusion_model.eval()
        if getattr(self.fusion_model, "expert_manager", None) is not None:
            raise RuntimeError("14.11M expert_manager must not be attached to Unified7ModalityFusionNet.")

        # Detached vision extractors (best_model.pt in outputs/final_experiments/unimodal/)
        uni_dir = self.exp_root / "unimodal"
        self.vision_experts: Dict[str, _VisionExpertType] = {}
        vision_specs: Tuple[Tuple[str, str, _VisionExpertType], ...] = (
            ("mammography", "mammography", MammographyClassifier(in_channels=1, d_embed=128)),
            ("ultrasound", "ultrasound", UltrasoundClassifier(in_channels=1, d_embed=128)),
            ("histopathology", "histopathology_idc", HistopathologyClassifier(in_channels=3, d_embed=128)),
            ("mri", "mri", MRIClassifier(in_channels=1, d_embed=128)),
        )
        for mod_key, folder, net in vision_specs:
            ckpt_file = uni_dir / folder / "best_model.pt"
            if not ckpt_file.is_file():
                raise FileNotFoundError(f"Unimodal vision checkpoint missing for {mod_key}: {ckpt_file}")
            sd = torch.load(ckpt_file, map_location="cpu", weights_only=False)
            net.load_state_dict(sd.get("model_state_dict", sd), strict=True)
            net.to(self.device)
            net.eval()
            self.vision_experts[mod_key] = net

        # Detached Clinical (30) and EHR (33) experts for diagnosis / survival / live SHAP
        clin_ckpt = uni_dir / "clinical_wbcd" / "best_model.pt"
        if not clin_ckpt.is_file():
            raise FileNotFoundError(f"Clinical checkpoint missing: {clin_ckpt}")
        self.clinical_expert = ClinicalDiagnosticMLP(in_features=30, d_embed=128)
        sd_c = torch.load(clin_ckpt, map_location="cpu", weights_only=False)
        self.clinical_expert.load_state_dict(sd_c.get("model_state_dict", sd_c), strict=True)
        self.clinical_expert.to(self.device)
        self.clinical_expert.eval()

        ehr_ckpt = uni_dir / "ehr_brca" / "best_model.pt"
        if not ehr_ckpt.is_file():
            raise FileNotFoundError(f"EHR checkpoint missing: {ehr_ckpt}")
        self.ehr_expert = EHRExpertMLP(in_features=33, d_embed=128)
        sd_e = torch.load(ehr_ckpt, map_location="cpu", weights_only=False)
        self.ehr_expert.load_state_dict(sd_e.get("model_state_dict", sd_e), strict=True)
        self.ehr_expert.to(self.device)
        self.ehr_expert.eval()

        # Parameter inventory (0.0856M core, 0.7429M with detached extractors; never 14.11M GSE45827)
        self.core_params = _count_model_params(self.fusion_model)
        self.detached_total_params = self.core_params + sum(
            _count_model_params(m)
            for m in (*self.vision_experts.values(), self.clinical_expert)
        )

        # Fit train-only tabular scalers strictly matching Phase 2/3 feature engineering
        self._init_tabular_preprocessors()
        gc.collect()

    def _init_tabular_preprocessors(self) -> None:
        self.artifacts_dir = resolve_project_path(self.settings.artifacts_dir)
        clin_csv = resolve_project_path("datasets/Clinical/data.csv")
        ehr_csv = resolve_project_path("datasets/EHR/BRCA.csv")
        rna_csv = resolve_project_path("datasets/Vision_Genomic_Fusion/RNA_CNV_ModelReady.csv")
        manifest_pq = resolve_project_path("outputs/tables/curated_master_manifest.parquet")

        if clin_csv.is_file() and ehr_csv.is_file() and rna_csv.is_file() and manifest_pq.is_file():
            self.tcga_splits = (
                pd.read_parquet(resolve_project_path("outputs/splits/tcga_paired_multimodal_splits.parquet"))
                .sort_values("patient_id")
                .reset_index(drop=True)
            )
            self._tcga_paired_count = int(len(self.tcga_splits))
            self._tcga_cv_folds = int(self.tcga_splits["fold"].nunique())
            self.manifest_df = pd.read_parquet(manifest_pq)

            # 1. Clinical WBCD (30 numeric features)
            clin_df, clin_cols = load_clinical_wbcd_dataframe(clin_csv)
            clin_df["patient_id"] = clin_df["id"].apply(lambda x: f"CLIN_{str(x).strip()}")
            clin_tr_pids = set(
                self.manifest_df[
                    (self.manifest_df["modality"] == "clinical") & (self.manifest_df["split"] == "train")
                ]["patient_id"]
            )
            self.clin_df = clin_df
            self.clin_cols = clin_cols
            clin_train_sub = pd.DataFrame(clin_df.loc[clin_df["patient_id"].isin(clin_tr_pids), clin_cols])
            self.clin_encoder = TabularFeatureEncoder("wbcd_api", numeric_cols=clin_cols).fit(clin_train_sub)
            self.clin_bg = torch.from_numpy(
                self.clin_encoder.transform(clin_train_sub.head(64))
            ).to(self.device)

            # 2. EHR BRCA (33-dim screening/survival)
            ehr_full = load_ehr_brca_dataframe(ehr_csv, drop_missing_targets=False, deduplicate=True)
            ehr_full["Patient_ID"] = ehr_full["Patient_ID"].astype(str).str.strip()
            self.ehr_cols = [c for c in list(EHR_NUM_COLS) + list(EHR_CAT_COLS) if c in ehr_full.columns]
            ehr_valid = ehr_full.dropna(subset=["Patient_Status"]).copy()
            ehr_tr_pids = set(
                self.manifest_df[
                    (self.manifest_df["modality"] == "ehr") & (self.manifest_df["split"] == "train")
                ]["patient_id"]
            )
            self.ehr_full = ehr_full
            ehr_brca_train_sub = pd.DataFrame(ehr_valid.loc[ehr_valid["Patient_ID"].isin(ehr_tr_pids), self.ehr_cols])
            self.ehr_brca_encoder = TabularFeatureEncoder(
                "ehr_brca_api",
                numeric_cols=[c for c in EHR_NUM_COLS if c in self.ehr_cols],
                categorical_cols=[c for c in EHR_CAT_COLS if c in self.ehr_cols],
                add_missing_indicators=True,
            ).fit(ehr_brca_train_sub)
            self.ehr_brca_bg = torch.from_numpy(
                self.ehr_brca_encoder.transform(ehr_brca_train_sub.head(64))
            ).to(self.device)

            # 3. TCGA Fold-4 encoders matching final_proposed_7mod.pt (ehr_in_features=30, rna_pca=16)
            folds = self.tcga_splits["fold"].to_numpy(dtype=int)
            fold_test = int(self.payload.get("fold", 4))
            fold_val = (fold_test + 1) % 5
            train_idx = [i for i in range(len(folds)) if folds[i] not in (fold_test, fold_val)]
            tcga_pids = self.tcga_splits["patient_id"].astype(str).tolist()

            ehr_aligned = pd.DataFrame({"Patient_ID": tcga_pids}).merge(
                ehr_full[["Patient_ID"] + self.ehr_cols].drop_duplicates(subset=["Patient_ID"]),
                on="Patient_ID",
                how="left",
            )
            ehr_tr_sub = pd.DataFrame(ehr_aligned.iloc[train_idx])
            ehr_tr_valid = pd.DataFrame(ehr_tr_sub[ehr_tr_sub["Age"].notna()])
            ehr_tcga_train_sub = pd.DataFrame(ehr_tr_valid.loc[:, self.ehr_cols])
            self.ehr_tcga_encoder = TabularFeatureEncoder(
                "tcga_ehr_f4_api",
                numeric_cols=[c for c in EHR_NUM_COLS if c in self.ehr_cols],
                categorical_cols=[c for c in EHR_CAT_COLS if c in self.ehr_cols],
                add_missing_indicators=True,
            ).fit(ehr_tcga_train_sub)
            self.ehr_tcga_bg = torch.from_numpy(
                self.ehr_tcga_encoder.transform(ehr_tcga_train_sub)
            ).to(self.device)

            rna_df = pd.read_csv(rna_csv)
            rna_df["Patient_ID"] = rna_df["Patient_ID"].astype(str).str.strip()
            self.rna_df = rna_df
            self.rna_cols = [c for c in rna_df.columns if c != "Patient_ID"]
            rna_aligned = pd.DataFrame({"Patient_ID": tcga_pids}).merge(rna_df, on="Patient_ID", how="left")
            rna_train_sub = pd.DataFrame(rna_aligned.iloc[train_idx].loc[:, self.rna_cols])
            self.rna_scaler = TabularFeatureEncoder("tcga_rna_f4_api", numeric_cols=self.rna_cols).fit(rna_train_sub)
            tr_rna_scaled = self.rna_scaler.transform(rna_train_sub).astype(np.float64)
            tr_pca16 = ((tr_rna_scaled - self.pca_mean[None, :]) @ self.pca_components.T).astype(np.float32)
            self.rna_pca_bg = torch.from_numpy(tr_pca16).to(self.device)
            self._datasets_available = True
            return

        # Cloud / slim mode: load pre-fitted scaler parameters & SHAP backgrounds without pyarrow RAM overhead
        bundle = load_tabular_runtime_artifacts(self.artifacts_dir, self.device)
        audit_p = self.exp_root / "phase1_audit_report.json"
        if audit_p.is_file():
            audit = json.loads(audit_p.read_text(encoding="utf-8"))
            tcga_folds_map = audit.get("tcga_5fold_patients") or {}
            self._tcga_paired_count = int(sum(int(v) for v in tcga_folds_map.values()) or 122)
            self._tcga_cv_folds = int(len(tcga_folds_map) or 5)
        else:
            self._tcga_paired_count = 122
            self._tcga_cv_folds = 5
        self.manifest_df = pd.DataFrame()
        self.clin_df = pd.DataFrame()
        self.ehr_full = pd.DataFrame()
        self.rna_df = pd.DataFrame()
        self.clin_cols = bundle.clin_cols
        self.clin_encoder = bundle.clin_encoder
        self.clin_bg = bundle.clin_bg
        self.ehr_cols = bundle.ehr_cols
        self.ehr_brca_encoder = bundle.ehr_brca_encoder
        self.ehr_brca_bg = bundle.ehr_brca_bg
        self.ehr_tcga_encoder = bundle.ehr_tcga_encoder
        self.ehr_tcga_bg = bundle.ehr_tcga_bg
        self.rna_cols = bundle.rna_cols
        self.rna_scaler = bundle.rna_scaler
        self.rna_pca_bg = bundle.rna_pca_bg
        self._datasets_available = False
        logger.info("Raw datasets/ absent; loaded pre-fitted cloud runtime preprocessors from %s.", self.artifacts_dir)

    def get_health(self) -> HealthResponse:
        if self._cached_health is not None:
            return self._cached_health

        if not self.model_ready:
            return HealthResponse(
                status="degraded",
                loaded_model=f"UNAVAILABLE ({self.startup_error or 'Model initialization failed'})",
                checkpoint_path=f"{self.settings.experiments_dir}/{self.settings.checkpoint_rel}",
                checkpoint_timestamp=self.ckpt_timestamp,
                device=str(self.device),
                active_parameters=0,
                active_params_m=0.0,
                detached_pipeline_parameters=0,
                detached_pipeline_params_m=0.0,
                gse45827_excluded=True,
                split_verification=None,
                supported_tasks=list(self.settings.allowed_tasks),
            )

        eval_dir = self.exp_root / "evaluation"
        prof_path = eval_dir / "efficiency_profiling.csv"
        core_prof: Dict[str, Any] = {}
        if prof_path.exists():
            prof_df = pd.read_csv(prof_path)
            sub = prof_df[prof_df["component"].astype(str).str.contains("final_proposed_7mod.pt", na=False)]
            if not sub.empty:
                core_prof = {str(k): sanitize_value(v) for k, v in sub.iloc[0].to_dict().items()}

        splits_dir = resolve_project_path("outputs/splits")
        split_summary: Optional[SplitVerificationSummary] = None
        tr_p = splits_dir / "train_split_70_15_15.json"
        va_p = splits_dir / "val_split_70_15_15.json"
        te_p = splits_dir / "test_split_70_15_15.json"
        if tr_p.exists() and va_p.exists() and te_p.exists():
            tr_ids = json.loads(tr_p.read_text(encoding="utf-8"))["patient_ids"]
            va_ids = json.loads(va_p.read_text(encoding="utf-8"))["patient_ids"]
            te_ids = json.loads(te_p.read_text(encoding="utf-8"))["patient_ids"]
            verify_zero_patient_leakage(tr_ids, va_ids, te_ids)
            split_summary = SplitVerificationSummary(
                train_patients=len(tr_ids),
                val_patients=len(va_ids),
                test_patients=len(te_ids),
                tcga_paired_patients=int(getattr(self, "_tcga_paired_count", 122)),
                tcga_cv_folds=int(getattr(self, "_tcga_cv_folds", 5)),
                zero_leakage_verified=True,
            )

        self._cached_health = HealthResponse(
            status="ok",
            loaded_model="Unified7ModalityFusionNet (final_proposed_7mod.pt)",
            checkpoint_path=f"{self.settings.experiments_dir}/{self.settings.checkpoint_rel}",
            checkpoint_timestamp=self.ckpt_timestamp,
            device=str(self.device),
            active_parameters=self.core_params,
            active_params_m=round(self.core_params / 1e6, 4),
            detached_pipeline_parameters=self.detached_total_params,
            detached_pipeline_params_m=round(self.detached_total_params / 1e6, 4),
            core_weight_mb=opt_float(core_prof.get("weight_mb")),
            core_macs=opt_int(core_prof.get("total_macs")),
            core_mflops=opt_float(core_prof.get("mflops")),
            core_gflops=opt_float(core_prof.get("gflops")),
            cpu_mean_ms=opt_float(core_prof.get("cpu_mean_ms")),
            cpu_p95_ms=opt_float(core_prof.get("cpu_p95_ms")),
            gse45827_excluded=True,
            split_verification=split_summary,
            supported_tasks=list(self.payload.get("tasks", ["diagnosis", "t_stage", "survival"])),
        )
        return self._cached_health

    def get_models(self) -> ModelsResponse:
        if self._cached_models is not None:
            return self._cached_models

        master_csv = self.exp_root / "master_results_table.csv"
        if not master_csv.is_file():
            raise ResourceNotFoundError(
                f"Verified benchmark table not found: {master_csv}",
                error_code="BENCHMARK_CSV_MISSING",
            )
        master_df = pd.read_csv(master_csv)
        master_by_ckpt: Dict[str, Dict[str, Any]] = {}
        for rec in sanitize_records(master_df):
            ckpt_norm = str(rec.get("checkpoint_path") or "").replace("\\", "/")
            if ckpt_norm:
                master_by_ckpt[ckpt_norm] = rec

        entries: List[ModelEntry] = []
        root_dir = resolve_project_path(".")

        mm_candidates = [
            ("Multimodal", "proposed_7mod", "Exp 4: Proposed Unified 7-Mod (final_proposed_7mod.pt)", self.exp_root / "multimodal" / "final_proposed_7mod.pt"),
            ("Multimodal", "proposed_legacy_alias", "Exp 4: Proposed Unified 7-Mod (final_proposed_model.pt)", self.exp_root / "multimodal" / "final_proposed_model.pt"),
            ("Multimodal", "concat_baseline", "Exp 2: ConcatFusionNet Baseline", self.exp_root / "multimodal" / "concat_baseline" / "best_model.pt"),
            ("Multimodal", "late_fusion_baseline", "Exp 3: LateFusionEnsemble Baseline", self.exp_root / "multimodal" / "late_fusion" / "best_model.pt"),
        ]
        for cat, mid, dname, p in mm_candidates:
            if not p.exists():
                continue
            rel = str(p.relative_to(root_dir)).replace("\\", "/")
            st_p = p.stat()
            row_m = master_by_ckpt.get(rel, {})
            if mid == "proposed_legacy_alias":
                row_m = master_by_ckpt.get("outputs/final_experiments/multimodal/final_proposed_7mod.pt", {})
            entries.append(
                ModelEntry(
                    category=cat,
                    model_id=mid,
                    display_name=dname,
                    cohort=row_m.get("cohort") or "TCGA-BRCA Paired (n=122) + Screening",
                    checkpoint_path=rel,
                    file_size_bytes=int(st_p.st_size),
                    file_size_mb=round(st_p.st_size / (1024 * 1024), 4),
                    modified_at=datetime.fromtimestamp(st_p.st_mtime, tz=timezone.utc).isoformat(),
                    parameters=opt_int(row_m.get("total_parameters")),
                    metrics={
                        k: sanitize_value(row_m[k])
                        for k in ("roc_auc", "pr_auc", "accuracy", "f1_score", "cv_roc_auc_mean_sd", "ece_temp_scaled", "brier_temp_scaled")
                        if k in row_m and row_m[k] is not None
                    },
                )
            )

        for cat_name, folder in (("Dual-Modal", "dual_modal"), ("Unimodal", "unimodal")):
            base_dir = self.exp_root / folder
            for ckpt_p in sorted(base_dir.glob("*/best_model.pt")):
                rel = str(ckpt_p.relative_to(root_dir)).replace("\\", "/")
                st_p = ckpt_p.stat()
                row_m = master_by_ckpt.get(rel, {})
                m_json_path = ckpt_p.parent / "metrics.json"
                m_json: Dict[str, Any] = {}
                if m_json_path.exists():
                    m_json = json.loads(m_json_path.read_text(encoding="utf-8"))
                merged_metrics = {
                    k: sanitize_value(row_m.get(k) if row_m.get(k) is not None else m_json.get(k))
                    for k in ("roc_auc", "pr_auc", "accuracy", "f1_score", "balanced_accuracy", "cv_roc_auc_mean_sd", "brier_score", "ece")
                    if (row_m.get(k) is not None or m_json.get(k) is not None)
                }
                entries.append(
                    ModelEntry(
                        category=cat_name,
                        model_id=ckpt_p.parent.name,
                        display_name=str(row_m.get("display_name") or ckpt_p.parent.name),
                        cohort=row_m.get("cohort"),
                        checkpoint_path=rel,
                        file_size_bytes=int(st_p.st_size),
                        file_size_mb=round(st_p.st_size / (1024 * 1024), 4),
                        modified_at=datetime.fromtimestamp(st_p.st_mtime, tz=timezone.utc).isoformat(),
                        parameters=opt_int(row_m.get("total_parameters")),
                        metrics=merged_metrics,
                    )
                )

        self._cached_models = ModelsResponse(total_models=len(entries), models=entries)
        return self._cached_models

    def get_benchmarks(self) -> BenchmarksResponse:
        if self._cached_benchmarks is not None:
            return self._cached_benchmarks

        eval_dir = self.exp_root / "evaluation"
        required_tables = {
            "master_results_table": self.exp_root / "master_results_table.csv",
            "missing_modality_ablations": eval_dir / "missing_modality_ablations.csv",
            "busi_ultrasound_noise": eval_dir / "busi_ultrasound_noise.csv",
            "efficiency_profiling": eval_dir / "efficiency_profiling.csv",
            "calibration_uncertainty_summary": eval_dir / "calibration_uncertainty_summary.csv",
            "faithfulness_ablation": eval_dir / "xai" / "faithfulness_ablation.csv",
            "statistical_validation": eval_dir / "statistical_validation.csv",
        }
        missing = [str(p.name) for p in required_tables.values() if not p.is_file()]
        if missing:
            raise ResourceNotFoundError(
                f"Missing benchmark CSV file(s): {', '.join(missing)}",
                error_code="BENCHMARK_CSV_MISSING",
            )
        self._cached_benchmarks = BenchmarksResponse(
            master_results_table=sanitize_records(pd.read_csv(required_tables["master_results_table"])),
            missing_modality_ablations=sanitize_records(pd.read_csv(required_tables["missing_modality_ablations"])),
            busi_ultrasound_noise=sanitize_records(pd.read_csv(required_tables["busi_ultrasound_noise"])),
            efficiency_profiling=sanitize_records(pd.read_csv(required_tables["efficiency_profiling"])),
            calibration_uncertainty_summary=sanitize_records(
                pd.read_csv(required_tables["calibration_uncertainty_summary"])
            ),
            faithfulness_ablation=sanitize_records(pd.read_csv(required_tables["faithfulness_ablation"])),
            statistical_validation=sanitize_records(pd.read_csv(required_tables["statistical_validation"])),
        )
        return self._cached_benchmarks

    def _encode_clinical(self, df_in: pd.DataFrame) -> Tuple[torch.Tensor, torch.Tensor, List[str], np.ndarray]:
        aligned = pd.DataFrame(index=pd.Index([0]), columns=pd.Index(self.clin_cols), dtype=np.float32)
        matched_cols = 0
        for col in self.clin_cols:
            if col in df_in.columns:
                val_num = float(np.asarray(pd.to_numeric(df_in[col].iloc[:1], errors="coerce"), dtype=np.float32)[0])
                aligned.loc[0, col] = val_num
                matched_cols += 1
        if matched_cols == 0:
            arr_raw = np.asarray(pd.to_numeric(df_in.iloc[0], errors="coerce"), dtype=np.float32)
            valid_count = int(np.isfinite(arr_raw[:30]).sum()) if arr_raw.shape[0] >= 30 else 0
            if arr_raw.shape[0] < 30 or valid_count < 10:
                raise PayloadValidationError(
                    "Clinical WBCD payload must include WBCD feature column names or 30 numeric values."
                )
            for idx_c, col in enumerate(self.clin_cols):
                aligned.loc[0, col] = float(arr_raw[idx_c])
        x_np = self.clin_encoder.transform(aligned)
        x_t = torch.from_numpy(x_np).to(self.device)
        with torch.no_grad():
            emb = self.clinical_expert.extract_features(x_t)[0]
        return emb, x_t, self.clin_cols, aligned.iloc[0].fillna(0.0).to_numpy(dtype=np.float32)

    def _encode_ehr(
        self, df_in: pd.DataFrame, task_type: str
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, torch.Tensor, List[str], np.ndarray]:
        aligned = pd.DataFrame({c: [np.nan] for c in self.ehr_cols})
        matched_cols = 0
        for col in self.ehr_cols:
            if col in df_in.columns:
                aligned[col] = df_in[col].iloc[:1].to_numpy()
                matched_cols += 1
        if matched_cols == 0:
            raise PayloadValidationError(
                f"EHR payload must match expected BRCA columns (e.g. {', '.join(EHR_NUM_COLS[:3])}, ER status)."
            )
        x_tcga = torch.from_numpy(self.ehr_tcga_encoder.transform(aligned)).to(self.device)
        x_brca = torch.from_numpy(self.ehr_brca_encoder.transform(aligned)).to(self.device)
        if task_type == "t_stage":
            return (
                None,
                x_tcga,
                x_tcga,
                self.ehr_tcga_bg,
                list(self.ehr_tcga_encoder.output_feature_names),
                x_tcga[0].detach().cpu().numpy(),
            )
        with torch.no_grad():
            emb = self.ehr_expert.extract_features(x_brca)[0]
        return (
            emb,
            None,
            x_brca,
            self.ehr_brca_bg,
            list(self.ehr_brca_encoder.output_feature_names),
            x_brca[0].detach().cpu().numpy(),
        )

    def _encode_rna_cnv(self, df_in: pd.DataFrame) -> Tuple[torch.Tensor, List[str], np.ndarray]:
        if df_in.shape[1] == 16 and not set(self.rna_cols[:5]).issubset(df_in.columns):
            pca_np = _coerce_numeric_row(df_in.iloc[:1])
            names = [f"PCA_Component_{i + 1}" for i in range(16)]
            return torch.from_numpy(pca_np).to(self.device), names, pca_np[0]

        aligned = pd.DataFrame({c: [0.0] for c in self.rna_cols})
        matched = 0
        for col in self.rna_cols:
            if col in df_in.columns:
                col_arr = np.nan_to_num(
                    np.asarray(pd.to_numeric(df_in[col].iloc[:1], errors="coerce"), dtype=np.float32),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                aligned[col] = col_arr
                matched += 1
        if matched == 0:
            if df_in.shape[1] >= 331:
                vals = _coerce_numeric_row(df_in.iloc[:1, :331])
                aligned = pd.DataFrame(vals, columns=pd.Index(self.rna_cols))
            else:
                raise PayloadValidationError(
                    "Genomic RNA_CNV payload must contain TCGA gene symbols (331 features) or 16 PCA coordinates."
                )
        scaled331 = self.rna_scaler.transform(aligned.iloc[:1]).astype(np.float64)
        pca16 = ((scaled331 - self.pca_mean[None, :]) @ self.pca_components.T).astype(np.float32)
        names = [f"RNA_PCA_{i + 1:02d}" for i in range(16)]
        return torch.from_numpy(pca16).to(self.device), names, pca16[0]

    @staticmethod
    def _classify_triage(
        prob_cal: float, mc_std: float, task_type: str, active_count: int
    ) -> Tuple[str, str, str, str, str, str]:
        max_conf = max(prob_cal, 1.0 - prob_cal)
        pos_label = (
            "T2+ / Invasive High-Risk"
            if task_type == "t_stage"
            else ("High Survival Risk" if task_type == "survival" else "Malignant")
        )
        neg_label = (
            "T1 / Early Stage"
            if task_type == "t_stage"
            else ("Low Survival Risk" if task_type == "survival" else "Benign")
        )
        missing_note = (
            f" ({7 - active_count} missing modality input(s) were safely excluded with 0% influence.)"
            if active_count < 7
            else ""
        )
        if max_conf >= 0.65 and mc_std <= 0.08:
            if prob_cal >= 0.5:
                return (
                    "Tier 1 — AutoReport",
                    "tier-1",
                    "Action Required: Priority Specialist Confirmation",
                    f"Elevated Risk Indicated ({pos_label})",
                    f"Consistent model agreement ({max_conf:.0%} probability, low disagreement σ = {mc_std:.3f}) across available inputs.",
                    f"Expedite specialist oncology review and diagnostic confirmation aligned with the highlighted visual and feature evidence{missing_note}",
                )
            return (
                "Tier 1 — AutoReport",
                "tier-1",
                "Action Required: Routine Follow-Up Eligible",
                f"Low Risk Indicated ({neg_label})",
                f"Consistent low-risk agreement ({max_conf:.0%} probability, low disagreement σ = {mc_std:.3f}) across available inputs.",
                f"Eligible for standard screening follow-up cadence; confirm imaging/clinical concordance before automated sign-off{missing_note}",
            )
        if max_conf < 0.56 or mc_std > 0.14:
            return (
                "Tier 3 — EscalateUncertain",
                "tier-3",
                "Action Required: Specialist Review Recommended",
                "Borderline / Uncertain — Deferred to Human Specialist",
                "Inputs are borderline or incomplete; automated screening defers to a human radiologist or multidisciplinary tumor board.",
                "Escalate to a senior radiologist or multidisciplinary tumor board (MDT), and obtain missing complementary exams (e.g., contrast MRI or pathology) prior to clinical action.",
            )
        band = f"Moderate-High Risk ({pos_label})" if prob_cal >= 0.5 else f"Moderate-Low Risk ({neg_label})"
        return (
            "Tier 2 — StandardReview",
            "tier-2",
            "Action Required: Standard Clinician Review",
            band,
            "Moderate risk confidence across available inputs; standard clinician correlation is advised.",
            f"Route to attending breast specialist for standard correlative review alongside clinical history and Grad-CAM/SHAP evidence{missing_note}",
        )

    def predict(
        self,
        image_bytes: Dict[str, Tuple[str, bytes]],
        tabular_texts: Dict[str, Optional[str]],
        task_type: str = "t_stage",
    ) -> PredictResponse:
        response, _snapshot = self.predict_with_snapshot(
            image_bytes=image_bytes,
            tabular_texts=tabular_texts,
            task_type=task_type,
        )
        return response

    def predict_with_snapshot(
        self,
        image_bytes: Dict[str, Tuple[str, bytes]],
        tabular_texts: Dict[str, Optional[str]],
        task_type: str = "t_stage",
    ) -> Tuple[PredictResponse, Dict[str, Any]]:
        if not self.model_ready:
            raise MammoSenseAPIError(
                detail=f"Inference engine unavailable: {self.startup_error or 'Checkpoints missing.'}",
                status_code=503,
                error_code="MODEL_UNAVAILABLE",
            )
        t0 = time.perf_counter()
        t_clean = validate_task_type(task_type, allowed=self.settings.allowed_tasks)

        with self._infer_lock:
            tokens_7 = torch.zeros((1, 7, 128), dtype=torch.float32, device=self.device)
            mask_flags = [False] * 7
            gradcam_overlays: List[GradCAMOverlay] = []
            tabular_attributions: List[TabularAttributionBundle] = []

            # 1. Process uploaded images -> validation + embeddings + live Grad-CAM & Grad-CAM++
            for slot_idx, mod_key, disp_name, _ in MODALITY_META[:4]:
                if mod_key not in image_bytes:
                    continue
                fname, raw_bytes = image_bytes[mod_key]
                safe_name = validate_image_upload(
                    mod_key,
                    fname,
                    raw_bytes,
                    max_bytes=self.settings.max_image_bytes,
                    allowed_extensions=self.settings.allowed_image_extensions,
                )
                ext = safe_name.suffix.lower() or ".png"
                tmp_path: Optional[Path] = None
                try:
                    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
                        tmp_path = Path(tf.name)
                        tf.write(raw_bytes)
                    img_t = (
                        preprocess_modality_image(
                            tmp_path, modality=mod_key, config=self.config, augment=False
                        )
                        .unsqueeze(0)
                        .to(self.device)
                    )
                except PayloadValidationError:
                    raise
                except Exception as exc:
                    raise PayloadValidationError(f"Failed to preprocess image for {mod_key}: {exc}") from exc
                finally:
                    if tmp_path is not None and tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)

                net = self.vision_experts[mod_key]
                net.eval()
                with torch.no_grad():
                    logits_m = net(img_t)[0]
                    prob_m = float(F.softmax(logits_m, dim=-1)[0, 1].item())
                    emb_m = net.extract_features(img_t)
                tokens_7[0, slot_idx] = emb_m[0]
                mask_flags[slot_idx] = True

                target_idx = int(torch.argmax(logits_m, dim=-1)[0].item())
                tl = find_target_vision_layer(net)
                if tl is None:
                    raise ModelInferenceError(f"Could not locate Conv2d target layer for vision modality {mod_key!r}.")
                cam_gc = GradCAM(net, tl)
                gcpp = GradCAMPlusPlus(net, tl)
                try:
                    with torch.enable_grad():
                        hm_gc = cam_gc.generate(img_t, target_index=target_idx)
                        hm_gcpp = gcpp.generate(img_t, target_index=target_idx)
                finally:
                    cam_gc.close()
                    gcpp.close()

                arr = img_t[0].detach().cpu().numpy()
                if arr.shape[0] == 3:
                    disp = np.clip(np.transpose(arr, (1, 2, 0)) * 0.5 + 0.5, 0.0, 1.0)
                else:
                    disp = np.clip(arr[0] * 0.5 + 0.5, 0.0, 1.0)

                gradcam_overlays.append(
                    GradCAMOverlay(
                        modality_key=mod_key,
                        display_name=disp_name,
                        target_class_index=target_idx,
                        predicted_modality_prob=round(prob_m, 4),
                        original_image_base64=_render_png_base64(disp, None),
                        gradcam_overlay_base64=_render_png_base64(disp, hm_gc),
                        gradcam_pp_overlay_base64=_render_png_base64(disp, hm_gcpp),
                    )
                )
                del img_t, emb_m, logits_m, hm_gc, hm_gcpp, arr, disp, cam_gc, gcpp
                gc.collect()

            # 2. Encode ALL provided tabular modalities FIRST so SHAP evaluates the complete coalition
            raw_ehr_arg: Optional[torch.Tensor] = None
            raw_rna_arg: Optional[torch.Tensor] = None
            ehr_ctx: Optional[Tuple[torch.Tensor, torch.Tensor, List[str], np.ndarray]] = None
            shap_jobs: List[
                Tuple[
                    str,
                    str,
                    Callable[[torch.Tensor], torch.Tensor],
                    torch.Tensor,
                    torch.Tensor,
                    List[str],
                    np.ndarray,
                    int,
                ]
            ] = []

            clin_txt = tabular_texts.get("clinical")
            ehr_txt = tabular_texts.get("ehr")
            rna_txt = tabular_texts.get("rna_cnv")

            if clin_txt:
                df_c = parse_and_validate_tabular_payload(clin_txt, max_bytes=self.settings.max_tabular_bytes)
                c_emb, x_c, c_names, c_vals = self._encode_clinical(df_c)
                tokens_7[0, 4] = c_emb
                mask_flags[4] = True

                def _clin_prob(inp: torch.Tensor) -> torch.Tensor:
                    return F.softmax(self.clinical_expert(inp)[0], dim=-1)[:, 1]

                shap_jobs.append(
                    ("clinical", "Clinical Biomarkers (WBCD-30)", _clin_prob, x_c, self.clin_bg, c_names, c_vals, 20)
                )

            if ehr_txt:
                df_e = parse_and_validate_tabular_payload(ehr_txt, max_bytes=self.settings.max_tabular_bytes)
                e_emb, raw_ehr_arg, x_e_val, bg_e_val, e_names_val, e_vals_val = self._encode_ehr(df_e, t_clean)
                if e_emb is not None:
                    tokens_7[0, 5] = e_emb
                mask_flags[5] = True
                ehr_ctx = (x_e_val, bg_e_val, e_names_val, e_vals_val)

            if rna_txt:
                df_r = parse_and_validate_tabular_payload(rna_txt, max_bytes=self.settings.max_tabular_bytes)
                raw_rna_arg, r_names, r_vals = self._encode_rna_cnv(df_r)
                mask_flags[6] = True

                def _rna_prob(inp: torch.Tensor) -> torch.Tensor:
                    b = inp.shape[0]
                    t_rep = tokens_7.repeat(b, 1, 1)
                    m_rep = torch.tensor([mask_flags], dtype=torch.bool, device=self.device).repeat(b, 1)
                    e_rep = raw_ehr_arg.repeat(b, 1) if raw_ehr_arg is not None else None
                    out_b = self.fusion_model(t_rep, m_rep, task_type=t_clean, raw_ehr=e_rep, raw_rna=inp)
                    return F.softmax(out_b["logits"], dim=-1)[:, 1]

                shap_jobs.append(
                    ("rna_cnv", "Genomic RNA_CNV (PCA-16)", _rna_prob, raw_rna_arg, self.rna_pca_bg, r_names, r_vals, 16)
                )

            if ehr_ctx is not None:
                x_e_in, bg_e_in, e_feat_names, e_feat_vals = ehr_ctx
                if t_clean == "t_stage":
                    def _ehr_tstage_prob(inp: torch.Tensor) -> torch.Tensor:
                        b = inp.shape[0]
                        t_rep = tokens_7.repeat(b, 1, 1)
                        m_rep = torch.tensor([mask_flags], dtype=torch.bool, device=self.device).repeat(b, 1)
                        r_rep = raw_rna_arg.repeat(b, 1) if raw_rna_arg is not None else None
                        out_b = self.fusion_model(t_rep, m_rep, task_type="t_stage", raw_ehr=inp, raw_rna=r_rep)
                        return F.softmax(out_b["logits"], dim=-1)[:, 1]

                    pred_fn_e: Callable[[torch.Tensor], torch.Tensor] = _ehr_tstage_prob
                else:
                    def _ehr_expert_prob(inp: torch.Tensor) -> torch.Tensor:
                        return F.softmax(self.ehr_expert(inp)[0], dim=-1)[:, 1]

                    pred_fn_e = _ehr_expert_prob

                shap_jobs.insert(
                    1 if clin_txt else 0,
                    ("ehr", "EHR Clinical Record", pred_fn_e, x_e_in, bg_e_in, e_feat_names, e_feat_vals, 16),
                )

            if not any(mask_flags):
                raise PayloadValidationError(
                    "At least one modality image or tabular record must be supplied.",
                    status_code=400,
                    error_code="EMPTY_SUBMISSION",
                )

            for mod_k, disp_lbl, fn_shap, x_in, bg_in, feat_names, feat_vals, n_perm in shap_jobs:
                sv = compute_permutation_shap(fn_shap, x_in, bg_in, n_permutations=n_perm, seed=42)[0]
                order_top = np.argsort(-np.abs(sv))[:10]
                tabular_attributions.append(
                    TabularAttributionBundle(
                        modality_key=mod_k,
                        display_name=disp_lbl,
                        top_features=[
                            FeatureAttribution(
                                feature_name=feat_names[idx],
                                feature_value=round(float(feat_vals[idx]), 4),
                                shap_value=round(float(sv[idx]), 6),
                                abs_shap_value=round(float(abs(sv[idx])), 6),
                            )
                            for idx in order_top
                        ],
                    )
                )

            mask_t = torch.tensor([mask_flags], dtype=torch.bool, device=self.device)
            self.fusion_model.eval()
            with torch.no_grad():
                out = self.fusion_model(
                    tokens_7,
                    mask_t,
                    task_type=t_clean,
                    raw_ehr=raw_ehr_arg,
                    raw_rna=raw_rna_arg,
                )
                logits_np = out["logits"].detach().cpu().numpy()
                prob_raw = float(out["probabilities"][0, 1].item())
                weights = out["confidence_weights"][0].detach().cpu().numpy()

            for idx, is_present in enumerate(mask_flags):
                if not is_present and abs(float(weights[idx])) > 1e-9:
                    raise ModelInferenceError(
                        f"Missing-modality gating violation on slot {idx}: weight={weights[idx]}"
                    )

            temp = self.t_stage_temperature if t_clean == "t_stage" else 1.0
            scaler = TemperatureScaler(initial_temperature=temp)
            prob_cal = float(scaler.predict_proba(logits_np)[0])

            def _mc_forward_probs() -> np.ndarray:
                mc_out = self.fusion_model(
                    tokens_7,
                    mask_t,
                    task_type=t_clean,
                    raw_ehr=raw_ehr_arg,
                    raw_rna=raw_rna_arg,
                )
                return F.softmax(mc_out["logits"], dim=-1)[:, 1].detach().cpu().numpy()

            mc = compute_mc_dropout_uncertainty(
                _mc_forward_probs,
                model=self.fusion_model,
                n_passes=self.settings.mc_passes,
                seed=42,
            )

        mc_mean = float(mc["mc_mean_prob"][0])
        mc_std = float(mc["mc_std"][0])
        mc_var = float(mc["mc_variance"][0])
        pred_entropy = float(mc["predictive_entropy"][0])
        mut_info = float(mc["mutual_information"][0])

        active_cnt = sum(1 for m in mask_flags if m)
        tier, tier_code, action_headline, risk_band, rationale, next_step = self._classify_triage(
            prob_cal, mc_std, t_clean, active_cnt
        )
        agreement_pct = round(max(0.0, min(100.0, (1.0 - mc_std) * 100.0)), 1)
        if mc_std <= 0.08:
            conf_lvl = "High"
        elif mc_std <= 0.14:
            conf_lvl = "Moderate"
        else:
            conf_lvl = "Low (Uncertain)"
        conf_headline = f"Model Confidence: {conf_lvl} ({agreement_pct:.0f}% agreement across {self.settings.mc_passes} checks)"

        pred_label = int(prob_cal >= 0.5)
        if t_clean == "t_stage":
            pred_cls = "Pathologic T2+ (Invasive)" if pred_label == 1 else "Pathologic T1 (Early)"
        elif t_clean == "survival":
            pred_cls = "Elevated Survival Risk" if pred_label == 1 else "Favorable Survival"
        else:
            pred_cls = "Malignant" if pred_label == 1 else "Benign"

        breakdown = [
            ModalityBreakdownItem(
                slot_index=idx,
                modality_key=m_key,
                display_name=d_name,
                mask_value=1 if mask_flags[idx] else 0,
                present=bool(mask_flags[idx]),
                attention_weight=0.0 if not mask_flags[idx] else round(float(weights[idx]), 6),
                influence_pct=0.0 if not mask_flags[idx] else round(float(weights[idx]) * 100.0, 1),
                plain_status=(
                    f"Provided — {round(float(weights[idx]) * 100.0, 1)}% decision influence"
                    if mask_flags[idx]
                    else "Not Provided — Safely Ignored (0% influence)"
                ),
                source_type=src_t,
            )
            for idx, m_key, d_name, src_t in MODALITY_META
        ]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        snapshot = {
            "task_type": t_clean,
            "mask_flags": [bool(m) for m in mask_flags],
            "tokens_7": tokens_7[0].detach().cpu().tolist(),
            "tabular_texts": {
                "clinical": clin_txt,
                "ehr": ehr_txt,
                "rna_cnv": rna_txt,
            },
        }
        logger.info(
            "Inference task=%s active_mods=%d mask=%s cal_prob=%.4f mc_std=%.4f tier=%s latency_ms=%.2f",
            t_clean,
            active_cnt,
            [1 if m else 0 for m in mask_flags],
            prob_cal,
            mc_std,
            tier,
            latency_ms,
        )
        response = PredictResponse(
            task_type=t_clean,
            predicted_class=pred_cls,
            predicted_label=pred_label,
            raw_logits=[round(float(logits_np[0, 0]), 4), round(float(logits_np[0, 1]), 4)],
            raw_probability=round(prob_raw, 6),
            calibrated_probability=round(prob_cal, 6),
            temperature_used=round(temp, 4),
            mc_mean_probability=round(mc_mean, 6),
            mc_std=round(mc_std, 6),
            mc_variance=round(mc_var, 6),
            predictive_entropy=round(pred_entropy, 6),
            mutual_information=round(mut_info, 6),
            mc_passes=self.settings.mc_passes,
            agreement_pct=agreement_pct,
            confidence_level=conf_lvl,
            confidence_headline=conf_headline,
            triage_tier=tier,
            triage_code=tier_code,
            triage_action_headline=action_headline,
            triage_risk_band=risk_band,
            triage_rationale=rationale,
            recommended_next_step=next_step,
            active_modality_count=active_cnt,
            availability_mask=[1 if m else 0 for m in mask_flags],
            modality_breakdown=breakdown,
            gradcam_overlays=gradcam_overlays,
            tabular_attributions=tabular_attributions,
            inference_latency_ms=latency_ms,
            disclaimer=CLINICAL_DISCLAIMER,
        )
        return response, snapshot

    def simulate_from_snapshot(
        self,
        snapshot: Dict[str, Any],
        *,
        removed_modalities: Optional[List[str]] = None,
        modified_features: Optional[Dict[str, Any]] = None,
    ) -> PredictResponse:
        """Run genuine what-if simulation using saved latent tokens, encoders & fusion model."""
        if not self.model_ready:
            raise MammoSenseAPIError(
                detail=f"Inference engine unavailable: {self.startup_error or 'Checkpoints missing.'}",
                status_code=503,
                error_code="MODEL_UNAVAILABLE",
            )
        t0 = time.perf_counter()
        t_clean = validate_task_type(str(snapshot.get("task_type") or "diagnosis"), allowed=self.settings.allowed_tasks)

        valid_keys = {m[1] for m in MODALITY_META}
        removed_set = set()
        for raw_m in (removed_modalities or []):
            key_m = str(raw_m).strip().lower()
            if key_m:
                if key_m not in valid_keys:
                    raise PayloadValidationError(
                        f"Unknown modality key for simulation: {raw_m!r}.",
                        status_code=422,
                        error_code="INVALID_MODALITY_KEY",
                    )
                removed_set.add(key_m)

        base_mask = [bool(x) for x in list(snapshot.get("mask_flags") or [False] * 7)]
        if len(base_mask) != 7:
            raise PayloadValidationError("Corrupt simulation mask length; expected 7.", status_code=422)

        raw_tokens = snapshot.get("tokens_7")
        if raw_tokens is None:
            raise PayloadValidationError(
                "Simulation snapshot tokens unavailable for this historical report.",
                status_code=422,
                error_code="SIMULATION_SNAPSHOT_UNAVAILABLE",
            )

        mod_feats = {str(k): v for k, v in (modified_features or {}).items()}
        tab_texts = dict(snapshot.get("tabular_texts") or {})

        with self._infer_lock:
            tokens_7 = torch.tensor(raw_tokens, dtype=torch.float32, device=self.device).unsqueeze(0)
            mask_flags = list(base_mask)
            for idx, mod_key, _, _ in MODALITY_META:
                if mod_key in removed_set:
                    mask_flags[idx] = False
                    tokens_7[0, idx] = 0.0

            if not any(mask_flags):
                raise PayloadValidationError(
                    "Cannot remove every active modality during simulation; at least one modality must remain.",
                    status_code=422,
                    error_code="EMPTY_SIMULATION",
                )

            raw_ehr_arg: Optional[torch.Tensor] = None
            raw_rna_arg: Optional[torch.Tensor] = None
            ehr_ctx: Optional[Tuple[torch.Tensor, torch.Tensor, List[str], np.ndarray]] = None
            tabular_attributions: List[TabularAttributionBundle] = []
            shap_jobs: List[
                Tuple[
                    str,
                    str,
                    Callable[[torch.Tensor], torch.Tensor],
                    torch.Tensor,
                    torch.Tensor,
                    List[str],
                    np.ndarray,
                    int,
                ]
            ] = []

            def _apply_overrides(df_in: pd.DataFrame, target_mod: str, candidate_cols: Sequence[str]) -> pd.DataFrame:
                out_df = df_in.copy()
                col_lookup = {c.lower(): c for c in candidate_cols}
                for fk, fv in mod_feats.items():
                    clean_fk = fk.split(".", 1)[1] if fk.startswith(f"{target_mod}.") else fk
                    if clean_fk in out_df.columns:
                        out_df.loc[out_df.index[0], clean_fk] = fv
                    elif clean_fk.lower() in col_lookup:
                        real_col = col_lookup[clean_fk.lower()]
                        out_df.loc[out_df.index[0], real_col] = fv
                return out_df

            if mask_flags[4] and tab_texts.get("clinical"):
                df_c = parse_and_validate_tabular_payload(str(tab_texts["clinical"]), max_bytes=self.settings.max_tabular_bytes)
                df_c = _apply_overrides(df_c, "clinical", self.clin_cols)
                c_emb, x_c, c_names, c_vals = self._encode_clinical(df_c)
                tokens_7[0, 4] = c_emb

                def _clin_prob(inp: torch.Tensor) -> torch.Tensor:
                    return F.softmax(self.clinical_expert(inp)[0], dim=-1)[:, 1]

                shap_jobs.append(
                    ("clinical", "Clinical Biomarkers (WBCD-30)", _clin_prob, x_c, self.clin_bg, c_names, c_vals, 12)
                )

            if mask_flags[5] and tab_texts.get("ehr"):
                df_e = parse_and_validate_tabular_payload(str(tab_texts["ehr"]), max_bytes=self.settings.max_tabular_bytes)
                df_e = _apply_overrides(df_e, "ehr", self.ehr_cols)
                e_emb, raw_ehr_arg, x_e_val, bg_e_val, e_names_val, e_vals_val = self._encode_ehr(df_e, t_clean)
                if e_emb is not None:
                    tokens_7[0, 5] = e_emb
                ehr_ctx = (x_e_val, bg_e_val, e_names_val, e_vals_val)

            if mask_flags[6] and tab_texts.get("rna_cnv"):
                df_r = parse_and_validate_tabular_payload(str(tab_texts["rna_cnv"]), max_bytes=self.settings.max_tabular_bytes)
                df_r = _apply_overrides(df_r, "rna_cnv", self.rna_cols)
                raw_rna_arg, r_names, r_vals = self._encode_rna_cnv(df_r)
                # Direct overrides to RNA_PCA_01..16 if supplied
                for idx_r, r_nm in enumerate(r_names):
                    override_val = mod_feats.get(r_nm) or mod_feats.get(f"rna_cnv.{r_nm}")
                    if override_val is not None:
                        try:
                            num_r = float(override_val)
                            raw_rna_arg[0, idx_r] = num_r
                            r_vals[idx_r] = num_r
                        except (TypeError, ValueError):
                            pass

                def _rna_prob(inp: torch.Tensor) -> torch.Tensor:
                    b = inp.shape[0]
                    t_rep = tokens_7.repeat(b, 1, 1)
                    m_rep = torch.tensor([mask_flags], dtype=torch.bool, device=self.device).repeat(b, 1)
                    e_rep = raw_ehr_arg.repeat(b, 1) if raw_ehr_arg is not None else None
                    out_b = self.fusion_model(t_rep, m_rep, task_type=t_clean, raw_ehr=e_rep, raw_rna=inp)
                    return F.softmax(out_b["logits"], dim=-1)[:, 1]

                shap_jobs.append(
                    ("rna_cnv", "Genomic RNA_CNV (PCA-16)", _rna_prob, raw_rna_arg, self.rna_pca_bg, r_names, r_vals, 10)
                )

            if ehr_ctx is not None:
                x_e_in, bg_e_in, e_feat_names, e_feat_vals = ehr_ctx
                if t_clean == "t_stage":
                    def _ehr_tstage_prob(inp: torch.Tensor) -> torch.Tensor:
                        b = inp.shape[0]
                        t_rep = tokens_7.repeat(b, 1, 1)
                        m_rep = torch.tensor([mask_flags], dtype=torch.bool, device=self.device).repeat(b, 1)
                        r_rep = raw_rna_arg.repeat(b, 1) if raw_rna_arg is not None else None
                        out_b = self.fusion_model(t_rep, m_rep, task_type="t_stage", raw_ehr=inp, raw_rna=r_rep)
                        return F.softmax(out_b["logits"], dim=-1)[:, 1]

                    pred_fn_e: Callable[[torch.Tensor], torch.Tensor] = _ehr_tstage_prob
                else:
                    def _ehr_expert_prob(inp: torch.Tensor) -> torch.Tensor:
                        return F.softmax(self.ehr_expert(inp)[0], dim=-1)[:, 1]

                    pred_fn_e = _ehr_expert_prob

                shap_jobs.insert(
                    1 if mask_flags[4] else 0,
                    ("ehr", "EHR Clinical Record", pred_fn_e, x_e_in, bg_e_in, e_feat_names, e_feat_vals, 10),
                )

            for mod_k, disp_lbl, fn_shap, x_in, bg_in, feat_names, feat_vals, n_perm in shap_jobs:
                sv = compute_permutation_shap(fn_shap, x_in, bg_in, n_permutations=n_perm, seed=42)[0]
                order_top = np.argsort(-np.abs(sv))[:10]
                tabular_attributions.append(
                    TabularAttributionBundle(
                        modality_key=mod_k,
                        display_name=disp_lbl,
                        top_features=[
                            FeatureAttribution(
                                feature_name=feat_names[idx],
                                feature_value=round(float(feat_vals[idx]), 4),
                                shap_value=round(float(sv[idx]), 6),
                                abs_shap_value=round(float(abs(sv[idx])), 6),
                            )
                            for idx in order_top
                        ],
                    )
                )

            mask_t = torch.tensor([mask_flags], dtype=torch.bool, device=self.device)
            self.fusion_model.eval()
            with torch.no_grad():
                out = self.fusion_model(
                    tokens_7,
                    mask_t,
                    task_type=t_clean,
                    raw_ehr=raw_ehr_arg,
                    raw_rna=raw_rna_arg,
                )
                logits_np = out["logits"].detach().cpu().numpy()
                prob_raw = float(out["probabilities"][0, 1].item())
                weights = out["confidence_weights"][0].detach().cpu().numpy()

            temp = self.t_stage_temperature if t_clean == "t_stage" else 1.0
            scaler = TemperatureScaler(initial_temperature=temp)
            prob_cal = float(scaler.predict_proba(logits_np)[0])

            def _mc_forward_probs() -> np.ndarray:
                mc_out = self.fusion_model(
                    tokens_7,
                    mask_t,
                    task_type=t_clean,
                    raw_ehr=raw_ehr_arg,
                    raw_rna=raw_rna_arg,
                )
                return F.softmax(mc_out["logits"], dim=-1)[:, 1].detach().cpu().numpy()

            mc = compute_mc_dropout_uncertainty(
                _mc_forward_probs,
                model=self.fusion_model,
                n_passes=self.settings.mc_passes,
                seed=42,
            )

        mc_mean = float(mc["mc_mean_prob"][0])
        mc_std = float(mc["mc_std"][0])
        mc_var = float(mc["mc_variance"][0])
        pred_entropy = float(mc["predictive_entropy"][0])
        mut_info = float(mc["mutual_information"][0])
        active_cnt = sum(1 for m in mask_flags if m)
        tier, tier_code, action_headline, risk_band, rationale, next_step = self._classify_triage(
            prob_cal, mc_std, t_clean, active_cnt
        )
        agreement_pct = round(max(0.0, min(100.0, (1.0 - mc_std) * 100.0)), 1)
        conf_lvl = "High" if mc_std <= 0.08 else ("Moderate" if mc_std <= 0.14 else "Low (Uncertain)")
        conf_headline = f"Model Confidence: {conf_lvl} ({agreement_pct:.0f}% agreement across {self.settings.mc_passes} checks)"
        pred_label = int(prob_cal >= 0.5)
        if t_clean == "t_stage":
            pred_cls = "Pathologic T2+ (Invasive)" if pred_label == 1 else "Pathologic T1 (Early)"
        elif t_clean == "survival":
            pred_cls = "Elevated Survival Risk" if pred_label == 1 else "Favorable Survival"
        else:
            pred_cls = "Malignant" if pred_label == 1 else "Benign"

        breakdown = [
            ModalityBreakdownItem(
                slot_index=idx,
                modality_key=m_key,
                display_name=d_name,
                mask_value=1 if mask_flags[idx] else 0,
                present=bool(mask_flags[idx]),
                attention_weight=0.0 if not mask_flags[idx] else round(float(weights[idx]), 6),
                influence_pct=0.0 if not mask_flags[idx] else round(float(weights[idx]) * 100.0, 1),
                plain_status=(
                    f"Provided — {round(float(weights[idx]) * 100.0, 1)}% decision influence"
                    if mask_flags[idx]
                    else "Not Provided — Safely Ignored (0% influence)"
                ),
                source_type=src_t,
            )
            for idx, m_key, d_name, src_t in MODALITY_META
        ]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return PredictResponse(
            task_type=t_clean,
            predicted_class=pred_cls,
            predicted_label=pred_label,
            raw_logits=[round(float(logits_np[0, 0]), 4), round(float(logits_np[0, 1]), 4)],
            raw_probability=round(prob_raw, 6),
            calibrated_probability=round(prob_cal, 6),
            temperature_used=round(temp, 4),
            mc_mean_probability=round(mc_mean, 6),
            mc_std=round(mc_std, 6),
            mc_variance=round(mc_var, 6),
            predictive_entropy=round(pred_entropy, 6),
            mutual_information=round(mut_info, 6),
            mc_passes=self.settings.mc_passes,
            agreement_pct=agreement_pct,
            confidence_level=conf_lvl,
            confidence_headline=conf_headline,
            triage_tier=tier,
            triage_code=tier_code,
            triage_action_headline=action_headline,
            triage_risk_band=risk_band,
            triage_rationale=rationale,
            recommended_next_step=next_step,
            active_modality_count=active_cnt,
            availability_mask=[1 if m else 0 for m in mask_flags],
            modality_breakdown=breakdown,
            gradcam_overlays=[],
            tabular_attributions=tabular_attributions,
            inference_latency_ms=latency_ms,
            disclaimer=CLINICAL_DISCLAIMER,
        )

    def _first_valid_image_row(self, sub_df: pd.DataFrame) -> pd.Series:
        for _, row in sub_df.iterrows():
            p = resolve_project_path(str(row["file_path"]))
            if p.exists() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
                return row
        raise ResourceNotFoundError("No readable image files found for preset cohort.")

    def get_real_preset(self, preset_id: str) -> PresetCaseResponse:
        """Return real held-out patient inputs directly from disk (or bundled cloud demo presets)."""
        pid_key = preset_id.lower().strip()
        if not self._datasets_available:
            cached = load_cloud_preset(self.artifacts_dir, pid_key)
            if cached is not None:
                return cached
            raise ResourceNotFoundError(f"Unknown preset_id: {preset_id!r}", error_code="PRESET_NOT_FOUND")
        if pid_key in ("tcga_complete", "tcga_missing"):
            f4_test = self.tcga_splits[self.tcga_splits["fold"] == 4]["patient_id"].astype(str).tolist()
            ehr_set = set(self.ehr_full[self.ehr_full["Age"].notna()]["Patient_ID"].astype(str).tolist())
            tcga_man = self.manifest_df[self.manifest_df["patient_id"].isin(f4_test)]
            svs_pids = set(tcga_man[tcga_man["modality"] == "histopathology"]["patient_id"].astype(str))
            mri_pids = set(tcga_man[tcga_man["modality"] == "mri"]["patient_id"].astype(str))
            eligible = sorted(set(f4_test) & ehr_set & svs_pids & mri_pids)
            if not eligible:
                eligible = sorted(set(self.tcga_splits["patient_id"].astype(str)) & ehr_set & svs_pids & mri_pids)
            chosen_pid = eligible[0]

            svs_row = self._first_valid_image_row(
                pd.DataFrame(
                    self.manifest_df.loc[
                        (self.manifest_df["patient_id"] == chosen_pid)
                        & (self.manifest_df["modality"] == "histopathology")
                        & (~self.manifest_df["is_corrupted"].astype(bool))
                    ]
                )
            )
            mri_row = self._first_valid_image_row(
                pd.DataFrame(
                    self.manifest_df.loc[
                        (self.manifest_df["patient_id"] == chosen_pid)
                        & (self.manifest_df["modality"] == "mri")
                        & (~self.manifest_df["is_corrupted"].astype(bool))
                    ]
                )
            )

            ehr_series = pd.DataFrame(
                self.ehr_full.loc[self.ehr_full["Patient_ID"] == chosen_pid, self.ehr_cols]
            ).iloc[0]
            ehr_rec: Dict[str, Any] = {str(k): sanitize_value(v) for k, v in ehr_series.to_dict().items()}
            rna_series = self.rna_df.loc[self.rna_df["Patient_ID"] == chosen_pid, self.rna_cols].iloc[0].astype(float)
            rna_rec: Dict[str, Any] = {str(k): float(v) for k, v in rna_series.to_dict().items()}
            demo = pd.read_csv(
                resolve_project_path("datasets/Vision_Genomic_Fusion/Clinical_Demographic_Data.csv"),
                usecols=["Patient_ID", "diagnoses_ajcc_pathologic_t"],
            )
            demo["Patient_ID"] = demo["Patient_ID"].astype(str).str.strip()
            gt_t = str(demo[demo["Patient_ID"] == chosen_pid]["diagnoses_ajcc_pathologic_t"].iloc[0])

            svs_bytes = resolve_project_path(str(svs_row["file_path"])).read_bytes()
            mri_bytes = resolve_project_path(str(mri_row["file_path"])).read_bytes()

            if pid_key == "tcga_complete":
                imgs = [
                    PresetFileDescriptor(
                        modality_key="histopathology",
                        filename=Path(str(svs_row["file_path"])).name,
                        content_type="image/png",
                        base64_data=base64.b64encode(svs_bytes).decode("ascii"),
                    ),
                    PresetFileDescriptor(
                        modality_key="mri",
                        filename=Path(str(mri_row["file_path"])).name,
                        content_type="image/png",
                        base64_data=base64.b64encode(mri_bytes).decode("ascii"),
                    ),
                ]
                return PresetCaseResponse(
                    preset_id="tcga_complete",
                    title="Complete TCGA-BRCA Paired Patient (4 Modalities)",
                    description="Held-out fold-4 TCGA-BRCA test patient with Histopathology SVS + Breast MRI + EHR + RNA_CNV-331.",
                    patient_id=chosen_pid,
                    task_type="t_stage",
                    ground_truth_label=f"AJCC Pathologic T: {gt_t}",
                    images=imgs,
                    ehr_data=ehr_rec,
                    rna_cnv_data=rna_rec,
                )

            imgs = [
                PresetFileDescriptor(
                    modality_key="histopathology",
                    filename=Path(str(svs_row["file_path"])).name,
                    content_type="image/png",
                    base64_data=base64.b64encode(svs_bytes).decode("ascii"),
                )
            ]
            return PresetCaseResponse(
                preset_id="tcga_missing",
                title="Incomplete TCGA-BRCA Patient (MRI & EHR Omitted)",
                description="Real missing-modality clinical scenario: only Histopathology SVS + RNA_CNV-331 supplied (5 slots masked to w_k=0).",
                patient_id=chosen_pid,
                task_type="t_stage",
                ground_truth_label=f"AJCC Pathologic T: {gt_t}",
                images=imgs,
                ehr_data=None,
                rna_cnv_data=rna_rec,
            )

        if pid_key in ("screening_multimodal", "screening_benign"):
            target_lbl = 0 if pid_key == "screening_benign" else 1
            us_row = self._first_valid_image_row(
                pd.DataFrame(
                    self.manifest_df.loc[
                        (self.manifest_df["modality"] == "ultrasound")
                        & (self.manifest_df["split"] == "test")
                        & (self.manifest_df["label"] == target_lbl)
                        & (~self.manifest_df["is_corrupted"].astype(bool))
                    ]
                ).sort_values("sample_id")
            )
            mam_row = self._first_valid_image_row(
                pd.DataFrame(
                    self.manifest_df.loc[
                        (self.manifest_df["modality"] == "mammography")
                        & (self.manifest_df["split"] == "test")
                        & (self.manifest_df["label"] == target_lbl)
                        & (~self.manifest_df["is_corrupted"].astype(bool))
                    ]
                ).sort_values("sample_id")
            )
            clin_te_pid = (
                self.manifest_df.loc[
                    (self.manifest_df["modality"] == "clinical")
                    & (self.manifest_df["split"] == "test")
                    & (self.manifest_df["label"] == target_lbl),
                    "patient_id",
                ]
                .astype(str)
                .sort_values()
                .iloc[0]
            )
            clin_series = pd.DataFrame(
                self.clin_df.loc[self.clin_df["patient_id"] == clin_te_pid, self.clin_cols]
            ).iloc[0].astype(float)
            clin_rec: Dict[str, Any] = {str(k): float(v) for k, v in clin_series.to_dict().items()}
            lbl_text = "Benign (0)" if target_lbl == 0 else "Malignant (1)"
            title_txt = (
                "Benign Lesion Screening Workup (Mammo + Ultrasound + WBCD)"
                if target_lbl == 0
                else "Screening Malignancy Assessment (Mammo + Ultrasound + WBCD)"
            )
            return PresetCaseResponse(
                preset_id=pid_key,
                title=title_txt,
                description="Held-out patient-disjoint test samples from CBIS-DDSM, BUSI Ultrasound, and WBCD Clinical.",
                patient_id=f"{us_row['patient_id']} + {clin_te_pid}",
                task_type="diagnosis",
                ground_truth_label=lbl_text,
                images=[
                    PresetFileDescriptor(
                        modality_key="mammography",
                        filename=Path(str(mam_row["file_path"])).name,
                        content_type="image/png",
                        base64_data=base64.b64encode(resolve_project_path(str(mam_row["file_path"])).read_bytes()).decode("ascii"),
                    ),
                    PresetFileDescriptor(
                        modality_key="ultrasound",
                        filename=Path(str(us_row["file_path"])).name,
                        content_type="image/png",
                        base64_data=base64.b64encode(resolve_project_path(str(us_row["file_path"])).read_bytes()).decode("ascii"),
                    ),
                ],
                clinical_data=clin_rec,
            )

        raise ResourceNotFoundError(f"Unknown preset_id: {preset_id!r}", error_code="PRESET_NOT_FOUND")
