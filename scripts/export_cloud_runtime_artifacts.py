"""Export compact cloud-portable preprocessor artifacts and demo presets from local datasets.

This script reads frozen local ``datasets/`` and ``outputs/`` read-only and saves compact
non-PHI runtime assets into ``backend/artifacts/`` so Render deployments can run live PyTorch
inference without bundling the multi-gigabyte ``datasets/`` folder.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.inference_service import CDSSInferenceService
from backend.app.services.runtime_artifacts import save_cloud_presets, save_tabular_runtime_artifacts
from src.utils.paths import resolve_project_path


def main() -> int:
    service = CDSSInferenceService()
    artifacts_dir = resolve_project_path(service.settings.artifacts_dir)

    save_tabular_runtime_artifacts(
        artifacts_dir,
        clin_cols=service.clin_cols,
        clin_encoder=service.clin_encoder,
        clin_bg=service.clin_bg,
        ehr_cols=service.ehr_cols,
        ehr_brca_encoder=service.ehr_brca_encoder,
        ehr_brca_bg=service.ehr_brca_bg,
        ehr_tcga_encoder=service.ehr_tcga_encoder,
        ehr_tcga_bg=service.ehr_tcga_bg,
        rna_cols=service.rna_cols,
        rna_scaler=service.rna_scaler,
        rna_pca_bg=service.rna_pca_bg,
    )

    presets = [
        service.get_real_preset("tcga_complete"),
        service.get_real_preset("tcga_missing"),
        service.get_real_preset("screening_multimodal"),
    ]
    save_cloud_presets(artifacts_dir, presets)

    print(f"Exported cloud runtime artifacts to: {artifacts_dir}")
    for p in sorted(artifacts_dir.rglob("*")):
        if p.is_file():
            print(f"  - {p.relative_to(PROJECT_ROOT)} ({p.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
