"""Automated tests for Phase 9 Advanced Explainable AI, Counterfactual & What-If Simulation."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.core.config import get_settings
from backend.app.database.session import reset_initialized_cache
from backend.app.main import app
from backend.app.schemas.counterfactual import EXPLAINABILITY_SAFETY_NOTICE

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class AdvancedExplainabilityTests(unittest.TestCase):
    """Verify counterfactual reasoning, live PyTorch simulation, RBAC, error handling & UI integration."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._prev_db_url = os.environ.get("MAMMOSENSE_DATABASE_URL")
        cls._tmp_dir = tempfile.TemporaryDirectory()
        cls._db_path = Path(cls._tmp_dir.name) / "test_phase9_xai.db"
        os.environ["MAMMOSENSE_DATABASE_URL"] = f"sqlite:///{cls._db_path}"
        get_settings.cache_clear()
        reset_initialized_cache()

        cls._ctx = TestClient(app)
        cls.client = cls._ctx.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._ctx.__exit__(None, None, None)
        if cls._prev_db_url is None:
            os.environ.pop("MAMMOSENSE_DATABASE_URL", None)
        else:
            os.environ["MAMMOSENSE_DATABASE_URL"] = cls._prev_db_url
        get_settings.cache_clear()
        reset_initialized_cache()
        cls._tmp_dir.cleanup()

    def test_demo_counterfactual_simulation_and_modality_impact(self) -> None:
        # 1. Counterfactual endpoint
        r_cf = self.client.get("/explainability/counterfactual/demo_high_risk_complete")
        self.assertEqual(r_cf.status_code, 200)
        cf = r_cf.json()
        self.assertEqual(cf["safety_notice"], EXPLAINABILITY_SAFETY_NOTICE)
        self.assertTrue(cf["is_demo"])
        self.assertIn("current_prediction", cf)
        self.assertIn("alternative_scenario", cf)
        self.assertIn("confidence_change", cf)
        self.assertGreaterEqual(len(cf["important_factors"]), 1)
        self.assertEqual(len(cf["reasoning_timeline"]), 6)

        # 2. Modality impact endpoint
        r_mi = self.client.get("/explainability/modality-impact/demo_high_risk_complete")
        self.assertEqual(r_mi.status_code, 200)
        mi = r_mi.json()
        self.assertEqual(mi["safety_notice"], EXPLAINABILITY_SAFETY_NOTICE)
        self.assertEqual(len(mi["impacts"]), 7)
        self.assertIn(mi["modality"], ("histopathology", "mri", "ehr", "rna_cnv"))
        present_mods = [i for i in mi["impacts"] if i["present"]]
        absent_mods = [i for i in mi["impacts"] if not i["present"]]
        self.assertEqual(len(present_mods), 4)
        self.assertTrue(all(abs(i["attention_weight"]) == 0.0 for i in absent_mods))

        # 3. What-If Simulation removing MRI and verifying real mask & delta
        r_sim = self.client.post(
            "/explainability/simulation/demo_high_risk_complete",
            json={"removed_modalities": ["mri"], "modified_features": {}},
        )
        self.assertEqual(r_sim.status_code, 200)
        sim = r_sim.json()
        self.assertEqual(sim["safety_notice"], EXPLAINABILITY_SAFETY_NOTICE)
        self.assertNotIn("mri", sim["after"]["active_modalities"])
        self.assertIn("mri", sim["after"]["masked_modalities"])
        self.assertAlmostEqual(sim["after"]["modality_weights"]["mri"], 0.0, places=6)
        self.assertAlmostEqual(
            sim["difference"],
            round((sim["after"]["confidence"] - sim["before"]["confidence"]) * 100.0, 2),
            places=2,
        )

    def test_simulation_on_clinical_demo_with_feature_perturbation(self) -> None:
        r_sim = self.client.post(
            "/explainability/simulation/demo_early_cancer",
            json={
                "removed_modalities": ["ultrasound"],
                "modified_features": {"clinical.radius_mean": 9.8, "clinical.concavity_mean": 0.02},
            },
        )
        self.assertEqual(r_sim.status_code, 200)
        sim = r_sim.json()
        self.assertNotIn("ultrasound", sim["after"]["active_modalities"])
        self.assertEqual(sim["after"]["modality_weights"]["ultrasound"], 0.0)
        self.assertTrue(isinstance(sim["new_prediction"], str) and len(sim["new_prediction"]) > 0)

    def test_invalid_report_and_invalid_simulation_requests(self) -> None:
        r_404_cf = self.client.get("/explainability/counterfactual/does_not_exist_123")
        self.assertEqual(r_404_cf.status_code, 404)

        r_bad_mod = self.client.post(
            "/explainability/simulation/demo_high_risk_complete",
            json={"removed_modalities": ["nonexistent_modality"], "modified_features": {}},
        )
        self.assertEqual(r_bad_mod.status_code, 422)

        r_empty_sim = self.client.post(
            "/explainability/simulation/demo_mixed_unimodal_mri",
            json={"removed_modalities": ["mri"], "modified_features": {}},
        )
        self.assertEqual(r_empty_sim.status_code, 422)

    def test_persisted_report_rbac_and_live_simulation(self) -> None:
        # Register Owner A and Other User B
        reg_a = self.client.post(
            "/auth/register",
            json={"name": "Dr A", "email": "dra_p9@example.com", "password": "Password123!", "role": "doctor"},
        )
        self.assertEqual(reg_a.status_code, 201)
        tok_a = reg_a.json()["access_token"]

        reg_b = self.client.post(
            "/auth/register",
            json={"name": "Dr B", "email": "drb_p9@example.com", "password": "Password123!", "role": "doctor"},
        )
        self.assertEqual(reg_b.status_code, 201)
        tok_b = reg_b.json()["access_token"]

        # Load real screening preset and run /predict as Dr A
        preset = self.client.get("/presets/screening_multimodal").json()
        r_pred = self.client.post(
            "/predict",
            headers={"Authorization": f"Bearer {tok_a}"},
            data={
                "task_type": "diagnosis",
                "patient_identifier": "PAT-P9-TEST",
                "clinical_data": json.dumps(preset["clinical_data"]),
            },
        )
        self.assertEqual(r_pred.status_code, 200, r_pred.text)
        report_id = r_pred.json()["report_id"]
        self.assertIsNotNone(report_id)

        # Unauthenticated fails with 401
        r_unauth = self.client.get(f"/explainability/counterfactual/{report_id}")
        self.assertEqual(r_unauth.status_code, 401)

        # Wrong owner fails with 403
        r_forbidden = self.client.post(
            f"/explainability/simulation/{report_id}",
            headers={"Authorization": f"Bearer {tok_b}"},
            json={"removed_modalities": [], "modified_features": {"clinical.radius_mean": 10.5}},
        )
        self.assertEqual(r_forbidden.status_code, 403)

        # Owner succeeds cleanly on counterfactual & feature simulation
        r_cf_ok = self.client.get(
            f"/explainability/counterfactual/{report_id}",
            headers={"Authorization": f"Bearer {tok_a}"},
        )
        self.assertEqual(r_cf_ok.status_code, 200)
        self.assertEqual(r_cf_ok.json()["report_id"], report_id)

        r_sim_ok = self.client.post(
            f"/explainability/simulation/{report_id}",
            headers={"Authorization": f"Bearer {tok_a}"},
            json={"removed_modalities": [], "modified_features": {"clinical.radius_mean": 10.2}},
        )
        self.assertEqual(r_sim_ok.status_code, 200)
        self.assertEqual(r_sim_ok.json()["safety_notice"], EXPLAINABILITY_SAFETY_NOTICE)

    def test_frontend_phase9_files_and_routes_present(self) -> None:
        required_files = [
            PROJECT_ROOT / "frontend/src/pages/AdvancedExplainabilityPage.tsx",
            PROJECT_ROOT / "frontend/src/components/explainability/CounterfactualCard.tsx",
            PROJECT_ROOT / "frontend/src/components/explainability/WhatIfSimulator.tsx",
            PROJECT_ROOT / "frontend/src/components/explainability/ModalityExplorer.tsx",
            PROJECT_ROOT / "frontend/src/components/explainability/FeatureImportanceChart.tsx",
            PROJECT_ROOT / "frontend/src/components/explainability/ConfidenceSimulator.tsx",
            PROJECT_ROOT / "frontend/src/components/explainability/ReasoningTimeline.tsx",
        ]
        for f in required_files:
            self.assertTrue(f.is_file(), f"Missing Phase 9 frontend file: {f}")

        app_tsx = (PROJECT_ROOT / "frontend/src/App.tsx").read_text(encoding="utf-8")
        self.assertIn("/advanced-explainability", app_tsx)


if __name__ == "__main__":
    unittest.main()
