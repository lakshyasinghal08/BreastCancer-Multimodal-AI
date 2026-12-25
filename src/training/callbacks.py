"""Early stopping and lightweight experiment telemetry tracking."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd
import psutil
import torch

from src.utils.export import compute_sha256
from src.utils.paths import ensure_dir, get_project_root, resolve_project_path


class EarlyStoppingController:
    """Monitors a validation metric and signals training termination upon stagnation."""

    def __init__(
        self,
        patience: int = 7,
        min_delta: float = 1e-4,
        mode: str = "max",
        metric_name: str = "roc_auc",
    ) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.metric_name = metric_name
        self.best_value: Optional[float] = None
        self.counter = 0
        self.should_stop = False

    def step(self, current_value: float) -> bool:
        """Update early stopping state; returns True when current_value is a new best."""
        if self.best_value is None:
            self.best_value = current_value
            return True

        improved = (
            current_value > self.best_value + self.min_delta
            if self.mode == "max"
            else current_value < self.best_value - self.min_delta
        )
        if improved:
            self.best_value = current_value
            self.counter = 0
            return True

        self.counter += 1
        if self.counter >= self.patience:
            self.should_stop = True
        return False


class ExperimentTracker:
    """Logs real runtime events and system resource telemetry during training/evaluation."""

    def __init__(
        self,
        experiment_id: str,
        experiments_dir: Union[str, Path] = "outputs/experiments",
        config: Optional[Dict[str, Any]] = None,
        seed: int = 42,
    ) -> None:
        self.experiment_id = experiment_id
        self.run_uuid = str(uuid.uuid4())
        self.started_at = datetime.now().isoformat()
        self.exp_dir = ensure_dir(resolve_project_path(experiments_dir) / experiment_id)
        self.start_time = time.perf_counter()
        self.events: List[Dict[str, Any]] = []
        self.config = config or {}
        self.seed = int(seed)
        self.metadata = self._collect_run_metadata()

    def _collect_run_metadata(self) -> Dict[str, Any]:
        root = get_project_root()
        git_commit = "unknown"
        try:
            res = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if res.returncode == 0:
                git_commit = res.stdout.strip()
        except Exception:
            pass

        manifest_path = root / "outputs" / "tables" / "curated_master_manifest.parquet"
        dataset_fp = compute_sha256(manifest_path)[:16] if manifest_path.exists() else "unindexed"
        return {
            "experiment_id": self.experiment_id,
            "run_uuid": self.run_uuid,
            "started_at": self.started_at,
            "git_commit_hash": git_commit,
            "dataset_version": dataset_fp,
            "random_seed": self.seed,
            "os": platform.platform(),
            "python": sys.version.split()[0],
            "torch": torch.__version__,
        }

    @staticmethod
    def get_hardware_telemetry() -> Dict[str, Any]:
        mem = psutil.virtual_memory()
        disk = psutil.disk_usage(str(get_project_root()))
        return {
            "cpu_percent": psutil.cpu_percent(interval=None),
            "ram_used_gb": round(mem.used / (1024**3), 2),
            "ram_total_gb": round(mem.total / (1024**3), 2),
            "disk_free_gb": round(disk.free / (1024**3), 2),
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A",
        }

    def log_event(self, event_name: str, payload: Dict[str, Any]) -> None:
        self.events.append(
            {
                "timestamp": datetime.now().isoformat(),
                "elapsed_sec": round(time.perf_counter() - self.start_time, 3),
                "event": event_name,
                "payload": payload,
                "telemetry": self.get_hardware_telemetry(),
            }
        )

    def finalize(self, summary_metrics: Optional[Dict[str, Any]] = None) -> Path:
        summary = {
            **self.metadata,
            "completed_at": datetime.now().isoformat(),
            "duration_sec": round(time.perf_counter() - self.start_time, 2),
            "hardware_summary": self.get_hardware_telemetry(),
            "software_versions": {
                "python": sys.version.split()[0],
                "torch": torch.__version__,
                "numpy": np.__version__,
                "pandas": pd.__version__,
            },
            "hyperparameters": self.config,
            "summary_metrics": summary_metrics or {},
            "event_count": len(self.events),
        }
        out_path = self.exp_dir / "experiment_summary.json"
        out_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        (self.exp_dir / "event_log.json").write_text(json.dumps(self.events, indent=2, default=str), encoding="utf-8")
        return out_path
