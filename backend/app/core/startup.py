"""Pre-flight startup validation and ephemeral filesystem guardrails for Render / Docker."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from src.utils.paths import get_project_root, resolve_project_path

from .config import get_settings
from .logging import get_logger

logger = get_logger("mammosense.startup")

_REQUIRED_CHECKPOINTS = (
    "multimodal/final_proposed_7mod.pt",
    "unimodal/mammography/best_model.pt",
    "unimodal/ultrasound/best_model.pt",
    "unimodal/histopathology_idc/best_model.pt",
    "unimodal/mri/best_model.pt",
    "unimodal/clinical_wbcd/best_model.pt",
    "unimodal/ehr_brca/best_model.pt",
)

_REQUIRED_BENCHMARK_CSVS = (
    "master_results_table.csv",
    "evaluation/missing_modality_ablations.csv",
    "evaluation/busi_ultrasound_noise.csv",
    "evaluation/efficiency_profiling.csv",
    "evaluation/calibration_uncertainty_summary.csv",
    "evaluation/xai/faithfulness_ablation.csv",
    "evaluation/statistical_validation.csv",
)

_REQUIRED_ARTIFACTS = (
    "tabular_runtime_meta.json",
    "tabular_runtime_state.npz",
    "presets/tcga_complete.json",
    "presets/tcga_missing.json",
    "presets/screening_multimodal.json",
    "presets/screening_benign.json",
)


def ensure_ephemeral_runtime_dirs() -> None:
    """Guarantee writable runtime dirs and single-thread BLAS/OMP caps for 512MB cloud hosts."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    tmp_root = Path(tempfile.gettempdir())
    mpl_dir = Path(os.environ.get("MPLCONFIGDIR") or (tmp_root / "mammosense_mpl"))
    torch_dir = Path(os.environ.get("TORCH_HOME") or (tmp_root / "mammosense_torch"))
    for d in (mpl_dir, torch_dir):
        try:
            d.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))
    os.environ.setdefault("TORCH_HOME", str(torch_dir))


@dataclass(frozen=True)
class StartupDiagnostics:
    """Structured pre-flight environment and asset report."""

    root_dir: str
    environment: str
    ready: bool
    missing_checkpoints: List[str] = field(default_factory=list)
    missing_benchmarks: List[str] = field(default_factory=list)
    missing_artifacts: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


def run_startup_validation(*, emit_logs: bool = True) -> StartupDiagnostics:
    """Audit config, directories, permissions, checkpoints, and benchmark CSVs cleanly before serving."""
    ensure_ephemeral_runtime_dirs()
    settings = get_settings()
    root = get_project_root()
    exp_root = resolve_project_path(settings.experiments_dir)
    art_root = resolve_project_path(settings.artifacts_dir)

    missing_ckpts: List[str] = []
    for rel in _REQUIRED_CHECKPOINTS:
        p = exp_root / rel
        if not p.is_file() or p.stat().st_size == 0:
            missing_ckpts.append(str(p))

    missing_csvs: List[str] = []
    for rel in _REQUIRED_BENCHMARK_CSVS:
        p = exp_root / rel
        if not p.is_file() or p.stat().st_size == 0:
            missing_csvs.append(str(p))

    missing_arts: List[str] = []
    for rel in _REQUIRED_ARTIFACTS:
        p = art_root / rel
        if not p.is_file() or p.stat().st_size == 0:
            missing_arts.append(str(p))

    warnings: List[str] = []
    errors: List[str] = []

    if settings.is_production and settings.uses_default_jwt_secret:
        warnings.append(
            "MAMMOSENSE_JWT_SECRET is using the fallback dev key while MAMMOSENSE_ENV=production; "
            "set a dedicated 32+ char secret in Render Environment."
        )
    if settings.is_production and settings.database_url == "sqlite:///backend/data/mammosense.db":
        warnings.append(
            "MAMMOSENSE_DATABASE_URL uses container-local SQLite on ephemeral disk; attach a Render "
            "Persistent Disk (/var/data) or PostgreSQL if accounts/reports must persist across redeploys."
        )

    # Verify temp directory writability for image preprocessing & matplotlib rendering
    try:
        with tempfile.NamedTemporaryFile(prefix="mammosense_preflight_", suffix=".tmp", delete=True) as tf:
            tf.write(b"ok")
    except Exception as exc:
        errors.append(f"Temporary filesystem directory is not writable: {exc}")

    # Verify SQLite parent folder can be created/written if sqlite:/// is configured
    if settings.database_url.startswith("sqlite:///") and not settings.database_url.endswith(":memory:"):
        raw_db = settings.database_url[len("sqlite:///") :]
        db_parent = (Path(raw_db) if Path(raw_db).is_absolute() else (root / raw_db)).parent
        try:
            db_parent.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            errors.append(f"SQLite storage directory {db_parent} is not writable: {exc}")

    if missing_ckpts:
        errors.append(f"Missing {len(missing_ckpts)} required model checkpoint(s): {', '.join(missing_ckpts[:3])}")
    if missing_csvs:
        warnings.append(f"Missing {len(missing_csvs)} benchmark CSV file(s) under {exp_root}")
    if missing_arts:
        warnings.append(f"Missing {len(missing_arts)} cloud runtime artifact(s) under {art_root}")

    if emit_logs:
        for msg in warnings:
            logger.warning("Startup validation notice: %s", msg)
        for msg in errors:
            logger.error("Startup validation failure: %s", msg)

    ready = len(errors) == 0
    if ready and emit_logs:
        logger.info(
            "Pre-flight startup validation passed (root=%s, env=%s, checkpoints=%d, benchmarks=%d, artifacts=%d).",
            root,
            settings.env,
            len(_REQUIRED_CHECKPOINTS),
            len(_REQUIRED_BENCHMARK_CSVS),
            len(_REQUIRED_ARTIFACTS),
        )
    return StartupDiagnostics(
        root_dir=str(root),
        environment=settings.env,
        ready=ready,
        missing_checkpoints=missing_ckpts,
        missing_benchmarks=missing_csvs,
        missing_artifacts=missing_arts,
        warnings=warnings,
        errors=errors,
    )
