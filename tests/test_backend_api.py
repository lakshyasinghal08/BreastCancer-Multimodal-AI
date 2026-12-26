"""Unit tests verifying FastAPI backend reliability, error handling, and missing-modality guarantees."""

from __future__ import annotations

import base64
import json
import unittest

from fastapi.testclient import TestClient

from backend.app.main import app


class TestBackendCDSSAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._ctx = TestClient(app)
        cls.client = cls._ctx.__enter__()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._ctx.__exit__(None, None, None)

    def test_health_models_and_benchmarks(self) -> None:
        h = self.client.get("/health")
        self.assertEqual(h.status_code, 200)
        hj = h.json()
        self.assertEqual(hj["status"], "ok")
        self.assertTrue(hj["gse45827_excluded"])
        self.assertEqual(hj["active_parameters"], 85638)

        m = self.client.get("/models")
        self.assertEqual(m.status_code, 200)
        self.assertGreaterEqual(m.json()["total_models"], 18)

        b = self.client.get("/benchmarks")
        self.assertEqual(b.status_code, 200)
        bj = b.json()
        for key in (
            "master_results_table",
            "missing_modality_ablations",
            "busi_ultrasound_noise",
            "efficiency_profiling",
            "calibration_uncertainty_summary",
            "faithfulness_ablation",
            "statistical_validation",
        ):
            self.assertGreater(len(bj[key]), 0)

    def test_validation_errors_return_400_or_422_not_500(self) -> None:
        # Empty submission
        r_empty = self.client.post("/predict", data={"task_type": "diagnosis"})
        self.assertEqual(r_empty.status_code, 400)

        # Header-only CSV
        r_hdr = self.client.post(
            "/predict",
            data={"task_type": "diagnosis", "clinical_data": "radius_mean,texture_mean\n"},
        )
        self.assertEqual(r_hdr.status_code, 422)

        # Corrupt image bytes
        r_bad_img = self.client.post(
            "/predict",
            data={"task_type": "diagnosis"},
            files={"ultrasound_file": ("bad.png", b"not-a-real-png-stream", "image/png")},
        )
        self.assertEqual(r_bad_img.status_code, 422)

        # Invalid EHR columns
        r_bad_ehr = self.client.post(
            "/predict",
            data={"task_type": "t_stage", "ehr_data": json.dumps({"UnknownCol": 123})},
        )
        self.assertEqual(r_bad_ehr.status_code, 422)

    def test_complete_and_missing_modality_predict_real_presets(self) -> None:
        # Complete 4-modality preset
        p1 = self.client.get("/presets/tcga_complete")
        self.assertEqual(p1.status_code, 200)
        j_p1 = p1.json()
        files1 = {
            f"{im['modality_key']}_file": (im["filename"], base64.b64decode(im["base64_data"]), im["content_type"])
            for im in j_p1["images"]
        }
        r1 = self.client.post(
            "/predict",
            files=files1,
            data={
                "task_type": j_p1["task_type"],
                "ehr_data": json.dumps(j_p1["ehr_data"]),
                "rna_cnv_data": json.dumps(j_p1["rna_cnv_data"]),
            },
        )
        self.assertEqual(r1.status_code, 200, r1.text)
        res1 = r1.json()
        self.assertEqual(res1["availability_mask"], [0, 0, 1, 1, 0, 1, 1])
        self.assertEqual(len(res1["tabular_attributions"]), 2)

        # Missing-modality preset (omits MRI & EHR)
        p2 = self.client.get("/presets/tcga_missing")
        self.assertEqual(p2.status_code, 200)
        j_p2 = p2.json()
        files2 = {
            f"{im['modality_key']}_file": (im["filename"], base64.b64decode(im["base64_data"]), im["content_type"])
            for im in j_p2["images"]
        }
        r2 = self.client.post(
            "/predict",
            files=files2,
            data={"task_type": j_p2["task_type"], "rna_cnv_data": json.dumps(j_p2["rna_cnv_data"])},
        )
        self.assertEqual(r2.status_code, 200, r2.text)
        res2 = r2.json()
        self.assertEqual(res2["availability_mask"], [0, 0, 1, 0, 0, 0, 1])
        for item in res2["modality_breakdown"]:
            if not item["present"]:
                self.assertEqual(item["attention_weight"], 0.0)
                self.assertEqual(item["influence_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
