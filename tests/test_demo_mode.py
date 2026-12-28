"""Integration tests for isolated Sample Data / Demo Showcase workflows."""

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

    def test_demo_catalog_and_isolated_e2e_predict_plus_pdf(self) -> None:
        # 1. List public demo cases without authentication
        res_list = self.client.get("/demo/cases")
        self.assertEqual(res_list.status_code, 200)
        catalog = res_list.json()
        self.assertEqual(catalog["safety_banner"], "Synthetic Demo Data - Not For Clinical Use")
        self.assertGreaterEqual(catalog["total_cases"], 4)

        case_ids = {c["demo_case_id"] for c in catalog["cases"]}
        self.assertIn("demo_complete_workup", case_ids)
        self.assertIn("demo_missing_modalities", case_ids)
        self.assertIn("demo_clinical_biomarkers_only", case_ids)

        # 2. Check unknown demo case cleanly returns 404
        res_missing = self.client.get("/demo/cases/unknown_demo_case")
        self.assertEqual(res_missing.status_code, 404)
        self.assertEqual(res_missing.json()["error_code"], "DEMO_CASE_NOT_FOUND")

        # 3. Load missing-modality demo case and run existing PyTorch pipeline with demo_mode=true
        res_case = self.client.get("/demo/cases/demo_missing_modalities")
        self.assertEqual(res_case.status_code, 200)
        dc = res_case.json()
        self.assertTrue(dc["is_synthetic_demo"])
        self.assertEqual(dc["safety_label"], "Synthetic Demo Data - Not For Clinical Use")
        self.assertEqual(dc["patient"]["demo_patient_id"], "DEMO-PAT-002")

        files_payload = [
            (
                f"{im['modality_key']}_file",
                (im["filename"], base64.b64decode(im["base64_data"]), im["content_type"]),
            )
            for im in dc["images"]
        ]
        res_pred = self.client.post(
            "/predict",
            data={
                "task_type": dc["task_type"],
                "demo_mode": "true",
                "rna_cnv_data": json.dumps(dc["rna_cnv_data"]),
            },
            files=files_payload,
        )
        self.assertEqual(res_pred.status_code, 200)
        pj = res_pred.json()
        self.assertIsNone(pj["case_id"])
        self.assertIsNone(pj["report_id"])
        self.assertEqual(pj["availability_mask"], [0, 0, 1, 0, 0, 0, 1])
        self.assertGreater(len(pj["gradcam_overlays"]), 0)
        self.assertGreater(len(pj["tabular_attributions"]), 0)

        # 4. Generate Demo PDF report without DB persistence
        pdf_resp = self.client.post(
            "/demo/report/pdf",
            json={
                "demo_case_id": dc["demo_case_id"],
                "demo_patient_id": dc["patient"]["demo_patient_id"],
                "demo_case_title": dc["title"],
                "task_type": dc["task_type"],
                "result": {
                    **pj,
                    "gradcam_overlays": [],
                },
            },
        )
        self.assertEqual(pdf_resp.status_code, 200)
        self.assertEqual(pdf_resp.headers.get("content-type"), "application/pdf")
        self.assertIn("MammoSense_Demo_Report_DEMO-PAT-002.pdf", pdf_resp.headers.get("content-disposition", ""))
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
