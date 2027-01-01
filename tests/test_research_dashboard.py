"""Automated tests for Phase 8 Research Validation Dashboard & Dataset Explorer APIs and UI contracts."""

from __future__ import annotations

import math
import re
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.core.exceptions import MammoSenseAPIError
from backend.app.main import app
from backend.app.services.research_service import ResearchService

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class ResearchDashboardTests(unittest.TestCase):
    """Verify Phase 8 research validation endpoints, privacy guarantees, error handling, and frontend wiring."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_research_metrics_endpoint_valid_and_finite(self) -> None:
        resp = self.client.get("/research/metrics?threshold=0.5")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()

        overview = data["overview"]
        self.assertEqual(overview["cohort_size"], 122)
        self.assertGreater(overview["roc_auc"], 0.0)
        self.assertTrue(math.isfinite(overview["ece_calibrated"]))
        self.assertEqual(overview["gpu_latency_status"], "N/A (CPU-only host)")

        curves = data["curve_models"]
        self.assertGreaterEqual(len(curves), 10)
        proposed = next(c for c in curves if c["model_id"] == "proposed_7mod_calibrated")
        self.assertEqual(proposed["n_samples"], 122)
        self.assertGreaterEqual(len(proposed["roc_points"]), 5)
        self.assertGreaterEqual(len(proposed["pr_points"]), 5)
        self.assertGreaterEqual(len(proposed["confusion_matrices"]), 9)
        for cm in proposed["confusion_matrices"]:
            self.assertEqual(cm["tp"] + cm["fp"] + cm["tn"] + cm["fn"], 122)

        self.assertEqual(len(data["calibration_raw_bins"]), 10)
        self.assertEqual(len(data["calibration_calibrated_bins"]), 10)
        self.assertGreaterEqual(len(data["experiment_timeline"]), 8)
        self.assertGreaterEqual(len(data["publication_evidence"]), 4)

    def test_research_comparison_and_efficiency_endpoints(self) -> None:
        resp = self.client.get("/research/comparison")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(len(data["multimodal_models"]), 3)
        self.assertGreaterEqual(len(data["unimodal_models"]), 10)
        self.assertGreaterEqual(len(data["efficiency_benchmarks"]), 10)
        self.assertTrue(
            all(row["gpu_latency_ms"] == "N/A (CPU-only host)" for row in data["efficiency_benchmarks"])
        )

    def test_research_ablation_and_missing_modality_endpoints(self) -> None:
        abl = self.client.get("/research/ablation")
        self.assertEqual(abl.status_code, 200)
        abl_json = abl.json()
        self.assertEqual(len(abl_json["rna_pca16_ablation"]), 6)
        self.assertGreater(abl_json["calibration_ablation"]["ece_reduction_pct"], 50.0)
        self.assertGreater(len(abl_json["ultrasound_noise_ablation"]), 5)

        mm = self.client.get("/research/missing-modality")
        self.assertEqual(mm.status_code, 200)
        mm_json = mm.json()
        self.assertGreaterEqual(len(mm_json["single_drop"]), 10)
        self.assertGreaterEqual(len(mm_json["multi_missing"]), 10)

    def test_dataset_explorer_anonymized_zero_phi(self) -> None:
        resp = self.client.get("/research/dataset")
        self.assertEqual(resp.status_code, 200)
        payload = resp.json()
        self.assertEqual(payload["total_unique_clean_patients"], 2685)
        self.assertEqual(payload["split_overlaps"]["train_val"], 0)
        self.assertEqual(payload["split_overlaps"]["train_test"], 0)
        self.assertEqual(payload["split_overlaps"]["val_test"], 0)
        self.assertEqual(len(payload["modality_breakdown"]), 7)
        self.assertEqual(len(payload["pairing_cardinality"]), 7)
        self.assertGreaterEqual(len(payload["class_distributions"]), 5)

        serialized = str(payload)
        # Ensure zero individual TCGA patient barcodes, CLIN IDs, CBIS IDs, or file paths appear
        self.assertIsNone(re.search(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}", serialized))
        self.assertNotIn("CLIN_", serialized)
        self.assertNotIn("CBIS_P_", serialized)
        self.assertNotIn(".png", serialized.lower())
        self.assertNotIn(".svs", serialized.lower())

    def test_missing_research_artifact_raises_structured_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = ResearchService(experiments_dir=Path(tmp))
            with self.assertRaises(MammoSenseAPIError) as ctx:
                svc.get_metrics()
            self.assertEqual(ctx.exception.status_code, 503)
            self.assertEqual(ctx.exception.error_code, "RESEARCH_ARTIFACT_UNAVAILABLE")

    def test_frontend_research_components_and_routes_present(self) -> None:
        expected_files = [
            PROJECT_ROOT / "frontend/src/components/research/MetricCard.tsx",
            PROJECT_ROOT / "frontend/src/components/research/ROCChart.tsx",
            PROJECT_ROOT / "frontend/src/components/research/ConfusionMatrix.tsx",
            PROJECT_ROOT / "frontend/src/components/research/ComparisonTable.tsx",
            PROJECT_ROOT / "frontend/src/components/research/AblationChart.tsx",
            PROJECT_ROOT / "frontend/src/components/research/CalibrationChart.tsx",
            PROJECT_ROOT / "frontend/src/components/research/DatasetExplorer.tsx",
            PROJECT_ROOT / "frontend/src/components/research/EvidenceCard.tsx",
            PROJECT_ROOT / "frontend/src/pages/ResearchDashboardPage.tsx",
            PROJECT_ROOT / "frontend/src/pages/DatasetExplorerPage.tsx",
            PROJECT_ROOT / "docs/RESEARCH_DOCUMENTATION.md",
        ]
        for file_path in expected_files:
            self.assertTrue(file_path.is_file(), f"Expected file missing: {file_path}")

        app_tsx = (PROJECT_ROOT / "frontend/src/App.tsx").read_text(encoding="utf-8")
        self.assertIn("/research-dashboard", app_tsx)
        self.assertIn("/dataset-explorer", app_tsx)


if __name__ == "__main__":
    unittest.main()
