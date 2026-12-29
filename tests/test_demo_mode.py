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
from backend.app.main import app


class TestDemoSampleDataWorkflow(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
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

    def test_seven_patient_demo_library_and_isolated_predict_plus_pdf(self) -> None:
        # 1. Verify full 7-patient Sample Dataset Library without auth
        res_list = self.client.get("/demo/cases")
        self.assertEqual(res_list.status_code, 200)
        catalog = res_list.json()
        self.assertEqual(catalog["safety_banner"], "Synthetic Demo Data - Not For Clinical Use")
        self.assertEqual(catalog["total_cases"], 7)

        case_ids = [c["demo_case_id"] for c in catalog["cases"]]
        expected_ids = [
            "demo_early_cancer",
            "demo_benign_lesion",
            "demo_high_risk_complete",
            "demo_mri_missing",
            "demo_histopathology_missing",
            "demo_genomic_missing",
            "demo_multimodality_rescue",
        ]
        for eid in expected_ids:
            self.assertIn(eid, case_ids)

        # 2. Check unknown demo case cleanly returns 404
        res_missing = self.client.get("/demo/cases/unknown_demo_case")
        self.assertEqual(res_missing.status_code, 404)
        self.assertEqual(res_missing.json()["error_code"], "DEMO_CASE_NOT_FOUND")

        # 3. Verify every single demo patient loads exact modalities and executes real PyTorch inference
        for cid in ("demo_benign_lesion", "demo_mri_missing", "demo_genomic_missing", "demo_multimodality_rescue"):
            rc = self.client.get(f"/demo/cases/{cid}")
            self.assertEqual(rc.status_code, 200, msg=rc.text)
            dc = rc.json()
            self.assertTrue(dc["is_synthetic_demo"])
            self.assertEqual(dc["safety_label"], "Synthetic Demo Data - Not For Clinical Use")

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
            # Missing modalities must receive strict 0.00% attention weight
            for item in pj["modality_breakdown"]:
                if not item["present"]:
                    self.assertEqual(item["attention_weight"], 0.0)

        # 4. Generate Demo PDF report without DB persistence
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
        self.assertEqual(pdf_resp.headers.get("content-type"), "application/pdf")
        self.assertTrue(pdf_resp.content.startswith(b"%PDF-1."))
        self.assertGreater(len(pdf_resp.content), 4000)

        # 5. Assert zero rows were touched in SQLite users/patients/clinical_cases/diagnostic_reports
        conn = sqlite3.connect(self._db_path)
        try:
            for tbl in ("users", "patients", "clinical_cases", "diagnostic_reports"):
                count = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
                self.assertEqual(count, 0, msg=f"Demo workflow must not write rows into {tbl}")
        finally:
            conn.close()
