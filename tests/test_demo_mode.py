"""Integration tests for 7-patient Sample Dataset Library, Demo isolation & System Monitoring."""

from __future__ import annotations

import base64
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.core.config import get_settings
from backend.app.database.session import reset_initialized_cache
from backend.app.demo.demo_loader import clear_demo_run_cache
from backend.app.main import app


class TestDemoSampleDataWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        clear_demo_run_cache()
        cls._prev_db_url = os.environ.get("MAMMOSENSE_DATABASE_URL")
        cls._tmp_dir = tempfile.TemporaryDirectory()
        cls._db_path = Path(cls._tmp_dir.name) / "test_demo_workflow.db"
        os.environ["MAMMOSENSE_DATABASE_URL"] = f"sqlite:///{cls._db_path}"
        get_settings.cache_clear()
        reset_initialized_cache()

        cls._ctx = TestClient(app)
        cls.client = cls._ctx.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        clear_demo_run_cache()
        cls._ctx.__exit__(None, None, None)
        if cls._prev_db_url is None:
            os.environ.pop("MAMMOSENSE_DATABASE_URL", None)
        else:
            os.environ["MAMMOSENSE_DATABASE_URL"] = cls._prev_db_url
        get_settings.cache_clear()
        reset_initialized_cache()
        cls._tmp_dir.cleanup()

    def test_system_status_monitoring_endpoint(self) -> None:
        resp = self.client.get("/system/status")
        self.assertEqual(resp.status_code, 200)
        js = resp.json()
        self.assertEqual(js["backend_status"], "ok")
        self.assertEqual(js["database_status"], "connected")
        self.assertEqual(js["api_status"], "healthy")
        self.assertEqual(js["inference_engine_status"], "ready")
        self.assertTrue(js["gse45827_excluded"])
        self.assertEqual(js["active_parameters"], 85638)
        self.assertIn(js["datasets_mode"], ("local_datasets", "cloud_runtime_artifacts"))
        self.assertTrue(js["server_time_utc"])

    def test_ten_patient_demo_library_run_report_explainability_and_pdf(self) -> None:
        # 1. Verify full 10-patient Sample Dataset Library without auth
        res_list = self.client.get("/demo/cases")
        self.assertEqual(res_list.status_code, 200)
        catalog = res_list.json()
        self.assertEqual(catalog["safety_banner"], "Synthetic Demo Data - Not For Clinical Use")
        self.assertEqual(catalog["total_cases"], 10)

        case_ids = [c["demo_case_id"] for c in catalog["cases"]]
        expected_ids = [
            "demo_early_cancer",
            "demo_benign_lesion",
            "demo_high_risk_complete",
            "demo_mri_missing",
            "demo_histopathology_missing",
            "demo_genomic_missing",
            "demo_multimodality_rescue",
            "demo_missing_clinical_ehr",
            "demo_early_stage_ultrasound",
            "demo_mixed_unimodal_mri",
        ]
        for eid in expected_ids:
            self.assertIn(eid, case_ids)

        # Verify query search and task_type filtering on /demo/cases
        res_filtered = self.client.get("/demo/cases", params={"task_type": "t_stage", "search": "MRI"})
        self.assertEqual(res_filtered.status_code, 200)
        self.assertGreaterEqual(res_filtered.json()["total_cases"], 4)

        # 2. Check unknown demo case cleanly returns 404 across all demo endpoints
        for route_tmpl in (
            "/demo/cases/unknown_demo_case",
            "/demo/report/unknown_demo_case",
            "/demo/explainability/unknown_demo_case",
        ):
            res_missing = self.client.get(route_tmpl)
            self.assertEqual(res_missing.status_code, 404)
            self.assertEqual(res_missing.json()["error_code"], "DEMO_CASE_NOT_FOUND")
        res_missing_post = self.client.post("/demo/run/unknown_demo_case")
        self.assertEqual(res_missing_post.status_code, 404)
        self.assertEqual(res_missing_post.json()["error_code"], "DEMO_CASE_NOT_FOUND")

        # 3. Verify one-click POST /demo/run/{id}, GET /demo/report/{id}, GET /demo/explainability/{id} & PDF
        for cid in ("demo_early_cancer", "demo_multimodality_rescue", "demo_mixed_unimodal_mri"):
            run_resp = self.client.post(f"/demo/run/{cid}")
            self.assertEqual(run_resp.status_code, 200, msg=run_resp.text)
            rj = run_resp.json()
            self.assertTrue(rj["is_synthetic_demo"])
            self.assertEqual(rj["safety_label"], "Synthetic Demo Data - Not For Clinical Use")
            for item in rj["result"]["modality_breakdown"]:
                if not item["present"]:
                    self.assertEqual(item["attention_weight"], 0.0)

            rep_resp = self.client.get(f"/demo/report/{cid}")
            self.assertEqual(rep_resp.status_code, 200, msg=rep_resp.text)
            self.assertEqual(rep_resp.json()["demo_case_id"], cid)

            xai_resp = self.client.get(f"/demo/explainability/{cid}")
            self.assertEqual(xai_resp.status_code, 200, msg=xai_resp.text)
            xj = xai_resp.json()
            self.assertTrue(xj["human_explanation"])
            self.assertTrue(xj["missing_modality_explanation"])

            pdf_get_resp = self.client.get(f"/demo/report/{cid}/pdf")
            self.assertEqual(pdf_get_resp.status_code, 200)
            self.assertEqual(pdf_get_resp.headers.get("content-type"), "application/pdf")
            self.assertTrue(pdf_get_resp.content.startswith(b"%PDF-1."))
            self.assertGreater(len(pdf_get_resp.content), 4000)

        # 4. Also verify client-driven GET /demo/cases/{id} + POST /predict (demo_mode=true) + POST /demo/report/pdf
        for cid in ("demo_benign_lesion", "demo_missing_clinical_ehr"):
            rc = self.client.get(f"/demo/cases/{cid}")
            self.assertEqual(rc.status_code, 200, msg=rc.text)
            dc = rc.json()
            self.assertTrue(dc["is_synthetic_demo"])
            self.assertTrue(dc["is_read_only"])

            files_payload = [
                (
                    f"{im['modality_key']}_file",
                    (im["filename"], base64.b64decode(im["base64_data"]), im["content_type"]),
                )
                for im in dc["images"]
            ]
            data_payload = {"task_type": dc["task_type"], "demo_mode": "true"}
            if dc.get("clinical_data"):
                data_payload["clinical_data"] = json.dumps(dc["clinical_data"])
            if dc.get("ehr_data"):
                data_payload["ehr_data"] = json.dumps(dc["ehr_data"])
            if dc.get("rna_cnv_data"):
                data_payload["rna_cnv_data"] = json.dumps(dc["rna_cnv_data"])

            res_pred = self.client.post("/predict", data=data_payload, files=files_payload)
            self.assertEqual(res_pred.status_code, 200, msg=res_pred.text)
            pj = res_pred.json()
            self.assertIsNone(pj["case_id"])
            self.assertIsNone(pj["report_id"])

        rc_last = self.client.get("/demo/cases/demo_multimodality_rescue").json()
        pdf_resp = self.client.post(
            "/demo/report/pdf",
            json={
                "demo_case_id": rc_last["demo_case_id"],
                "demo_patient_id": rc_last["patient"]["demo_patient_id"],
                "demo_case_title": rc_last["title"],
                "task_type": rc_last["task_type"],
                "result": {**pj, "gradcam_overlays": []},
            },
        )
        self.assertEqual(pdf_resp.status_code, 200)
        self.assertTrue(pdf_resp.content.startswith(b"%PDF-1."))

        # 5. Assert zero rows were touched in SQLite users/patients/clinical_cases/diagnostic_reports
        conn = sqlite3.connect(self._db_path)
        try:
            for tbl in ("users", "patients", "clinical_cases", "diagnostic_reports"):
                count = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
                self.assertEqual(count, 0, msg=f"Demo workflow must not write rows into {tbl}")
        finally:
            conn.close()

    def test_frontend_demo_components_and_routes_present(self) -> None:
        root = Path(__file__).resolve().parent.parent
        required_ui_files = [
            root / "frontend" / "src" / "components" / "SampleCaseModal.tsx",
            root / "frontend" / "src" / "components" / "GuidedTour.tsx",
            root / "frontend" / "src" / "pages" / "DemoPatientsPage.tsx",
            root / "frontend" / "src" / "hooks" / "useResearchDemo.ts",
        ]
        for ui_file in required_ui_files:
            self.assertTrue(ui_file.is_file(), msg=f"Missing frontend demo file: {ui_file}")

        app_tsx = (root / "frontend" / "src" / "App.tsx").read_text(encoding="utf-8")
        self.assertIn("/demo-patients", app_tsx)
        self.assertIn("DemoPatientsPage", app_tsx)
