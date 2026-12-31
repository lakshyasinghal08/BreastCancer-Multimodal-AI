"""Unit & integration tests verifying FastAPI CDSS inference, Auth, RBAC, SQLite persistence, and Case workflows."""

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


class TestBackendCDSSAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._prev_db_url = os.environ.get("MAMMOSENSE_DATABASE_URL")
        cls._tmp_dir = tempfile.TemporaryDirectory()
        cls._db_path = Path(cls._tmp_dir.name) / "test_cdss_api.db"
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

    def test_health_models_and_benchmarks(self) -> None:
        root_res = self.client.get("/")
        self.assertEqual(root_res.status_code, 200)
        rj = root_res.json()
        self.assertEqual(rj["service"], "MammoSense API")
        self.assertEqual(rj["status"], "online")
        self.assertEqual(rj["docs"], "/docs")
        self.assertEqual(rj["openapi"], "/openapi.json")
        self.assertEqual(rj["health"], "/health")
        self.assertEqual(rj["ready"], "/ready")

        h = self.client.get("/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.headers.get("x-content-type-options"), "nosniff")
        self.assertEqual(h.headers.get("x-frame-options"), "DENY")
        hj = h.json()
        self.assertEqual(hj["status"], "ok")
        self.assertEqual(hj["service"], "MammoSense API")
        self.assertEqual(hj["database"], "connected")
        self.assertEqual(hj["database_status"], "connected")
        self.assertEqual(hj["inference"], "ready")
        self.assertTrue(hj["gse45827_excluded"])
        self.assertEqual(hj["active_parameters"], 85638)

        rdy = self.client.get("/ready")
        self.assertEqual(rdy.status_code, 200)
        rdy_j = rdy.json()
        self.assertTrue(rdy_j["ready"])
        self.assertEqual(rdy_j["status"], "ready")
        self.assertEqual(rdy_j["checks"]["inference_service"], "ready")
        self.assertEqual(rdy_j["checks"]["database"], "connected")

        self.assertEqual(self.client.get("/docs").status_code, 200)
        self.assertEqual(self.client.get("/openapi.json").status_code, 200)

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
        r_empty = self.client.post("/predict", data={"task_type": "diagnosis"})
        self.assertEqual(r_empty.status_code, 400)
        self.assertIn("X-Request-ID", r_empty.headers)
        self.assertEqual(r_empty.json()["error_code"], "EMPTY_SUBMISSION")

        r_missing_preset = self.client.get("/presets/nonexistent_preset")
        self.assertEqual(r_missing_preset.status_code, 404)
        self.assertEqual(r_missing_preset.json()["error_code"], "PRESET_NOT_FOUND")

        r_bad_task = self.client.post(
            "/predict",
            data={"task_type": "invalid_task", "clinical_data": "radius_mean\n14.2\n"},
        )
        self.assertEqual(r_bad_task.status_code, 422)
        self.assertEqual(r_bad_task.json()["error_code"], "INVALID_TASK_TYPE")

        r_bad_ext = self.client.post(
            "/predict",
            data={"task_type": "diagnosis"},
            files={"ultrasound_file": ("scan.exe", b"MZ-not-an-image", "application/octet-stream")},
        )
        self.assertEqual(r_bad_ext.status_code, 422)
        self.assertEqual(r_bad_ext.json()["error_code"], "UNSUPPORTED_IMAGE_FORMAT")

        r_hdr = self.client.post(
            "/predict",
            data={"task_type": "diagnosis", "clinical_data": "radius_mean,texture_mean\n"},
        )
        self.assertEqual(r_hdr.status_code, 422)

        r_bad_img = self.client.post(
            "/predict",
            data={"task_type": "diagnosis"},
            files={"ultrasound_file": ("bad.png", b"not-a-real-png-stream", "image/png")},
        )
        self.assertEqual(r_bad_img.status_code, 422)

        r_bad_ehr = self.client.post(
            "/predict",
            data={"task_type": "t_stage", "ehr_data": json.dumps({"UnknownCol": 123})},
        )
        self.assertEqual(r_bad_ehr.status_code, 422)

    def test_complete_and_missing_modality_predict_real_presets(self) -> None:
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
        self.assertIsNone(res1["report_id"])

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


class TestBackendSaaSAuthAndCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._prev_db_url = os.environ.get("MAMMOSENSE_DATABASE_URL")
        cls._tmp_dir = tempfile.TemporaryDirectory()
        cls._db_path = Path(cls._tmp_dir.name) / "test_saas.db"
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

    def test_01_database_starts_empty_and_routes_protected(self) -> None:
        # Protected endpoints must reject anonymous calls
        self.assertEqual(self.client.get("/auth/me").status_code, 401)
        self.assertEqual(self.client.get("/cases").status_code, 401)
        self.assertEqual(
            self.client.post("/cases", json={"patient_identifier": "PAT-01", "task_type": "diagnosis"}).status_code,
            401,
        )
        self.assertEqual(self.client.get("/reports").status_code, 401)

        # Direct SQLite check: zero seed users, patients, cases, or reports
        conn = sqlite3.connect(str(self._db_path))
        try:
            for tbl in ("users", "patients", "clinical_cases", "diagnostic_reports"):
                count = conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
                self.assertEqual(count, 0, f"Expected empty initial table {tbl}")
        finally:
            conn.close()

    def test_02_register_login_invalid_credentials_and_password_hashing(self) -> None:
        # Register doctor
        reg_res = self.client.post(
            "/auth/register",
            json={
                "name": "Dr. Maya Verma",
                "email": "maya@hospital.org",
                "password": "StrongPassword123",
                "role": "doctor",
            },
        )
        self.assertEqual(reg_res.status_code, 201, reg_res.text)
        reg_json = reg_res.json()
        self.assertEqual(reg_json["token_type"], "bearer")
        self.assertEqual(reg_json["user"]["role"], "doctor")
        token = reg_json["access_token"]

        # Duplicate registration rejected
        dup_res = self.client.post(
            "/auth/register",
            json={
                "name": "Duplicate",
                "email": "maya@hospital.org",
                "password": "StrongPassword123",
                "role": "doctor",
            },
        )
        self.assertEqual(dup_res.status_code, 409)

        # Verify password is salted PBKDF2 in DB (not plaintext)
        conn = sqlite3.connect(str(self._db_path))
        try:
            stored_pw = conn.execute("SELECT hashed_password FROM users WHERE email = ?", ("maya@hospital.org",)).fetchone()[0]
            self.assertNotIn("StrongPassword123", stored_pw)
            self.assertTrue(stored_pw.startswith("pbkdf2_sha256$"))
        finally:
            conn.close()

        # Invalid password rejected with 401
        bad_login = self.client.post(
            "/auth/login",
            json={"email": "maya@hospital.org", "password": "WrongPassword!"},
        )
        self.assertEqual(bad_login.status_code, 401)
        self.assertEqual(bad_login.json()["error_code"], "INVALID_CREDENTIALS")

        # Valid login + /auth/me + /auth/logout
        good_login = self.client.post(
            "/auth/login",
            json={"email": "maya@hospital.org", "password": "StrongPassword123"},
        )
        self.assertEqual(good_login.status_code, 200)
        me_res = self.client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
        self.assertEqual(me_res.status_code, 200)
        self.assertEqual(me_res.json()["email"], "maya@hospital.org")

        logout_res = self.client.post("/auth/logout", headers={"Authorization": f"Bearer {token}"})
        self.assertEqual(logout_res.status_code, 200)
        self.assertEqual(logout_res.json()["status"], "logged_out")

        # Server-side revoked JWT must be rejected immediately after logout
        revoked_me = self.client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
        self.assertEqual(revoked_me.status_code, 401)
        self.assertEqual(revoked_me.json()["error_code"], "TOKEN_REVOKED")

    def test_03_end_to_end_case_creation_real_inference_rbac_and_history(self) -> None:
        # Login doctor
        doc_login = self.client.post(
            "/auth/login",
            json={"email": "maya@hospital.org", "password": "StrongPassword123"},
        )
        if doc_login.status_code != 200:
            doc_login = self.client.post(
                "/auth/register",
                json={
                    "name": "Dr. Maya Verma",
                    "email": "maya@hospital.org",
                    "password": "StrongPassword123",
                    "role": "doctor",
                },
            )
        doc_token = doc_login.json()["access_token"]
        doc_headers = {"Authorization": f"Bearer {doc_token}"}

        # Register researcher (separate user for RBAC isolation check)
        res_reg = self.client.post(
            "/auth/register",
            json={
                "name": "Alex Researcher",
                "email": "alex@lab.org",
                "password": "ResearchPassword123",
                "role": "researcher",
            },
        )
        self.assertEqual(res_reg.status_code, 201)
        res_headers = {"Authorization": f"Bearer {res_reg.json()['access_token']}"}

        # Step 1: Doctor creates a clinical case
        c_res = self.client.post(
            "/cases",
            headers=doc_headers,
            json={
                "patient_identifier": "TCGA-TEST-CASE-01",
                "task_type": "t_stage",
                "notes": "Real TCGA held-out test run",
            },
        )
        self.assertEqual(c_res.status_code, 201, c_res.text)
        case_id = c_res.json()["id"]
        self.assertEqual(c_res.json()["status"], "created")

        # Researcher cannot read or delete Doctor's case (403 RBAC isolation)
        self.assertEqual(self.client.get(f"/cases/{case_id}", headers=res_headers).status_code, 403)
        self.assertEqual(self.client.delete(f"/cases/{case_id}", headers=res_headers).status_code, 403)

        # Step 2: Run real PyTorch inference linked to case_id using held-out tcga_missing preset
        preset = self.client.get("/presets/tcga_missing").json()
        files = {
            f"{im['modality_key']}_file": (im["filename"], base64.b64decode(im["base64_data"]), im["content_type"])
            for im in preset["images"]
        }
        pred_res = self.client.post(
            "/predict",
            headers=doc_headers,
            files=files,
            data={
                "task_type": preset["task_type"],
                "case_id": case_id,
                "rna_cnv_data": json.dumps(preset["rna_cnv_data"]),
            },
        )
        self.assertEqual(pred_res.status_code, 200, pred_res.text)
        pred_json = pred_res.json()
        self.assertEqual(pred_json["case_id"], case_id)
        self.assertIsNotNone(pred_json["report_id"])

        # Step 3: Verify saved case details + report history
        detail_res = self.client.get(f"/cases/{case_id}", headers=doc_headers)
        self.assertEqual(detail_res.status_code, 200)
        detail = detail_res.json()
        self.assertEqual(detail["status"], "analyzed")
        self.assertEqual(len(detail["reports"]), 1)
        rep = detail["reports"][0]
        self.assertEqual(rep["id"], pred_json["report_id"])
        self.assertEqual(rep["modalities_used"], ["histopathology", "rna_cnv"])
        self.assertAlmostEqual(rep["confidence"], pred_json["calibrated_probability"], places=5)

        reports_list = self.client.get("/reports", headers=doc_headers)
        self.assertEqual(reports_list.status_code, 200)
        self.assertEqual(len(reports_list.json()), 1)

        # Step 4: Admin can audit cases cleanly
        adm_reg = self.client.post(
            "/auth/register",
            json={
                "name": "System Admin",
                "email": "admin@hospital.org",
                "password": "AdminPassword123",
                "role": "admin",
            },
        )
        self.assertEqual(adm_reg.status_code, 201)
        adm_headers = {"Authorization": f"Bearer {adm_reg.json()['access_token']}"}
        self.assertGreaterEqual(len(self.client.get("/cases", headers=adm_headers).json()), 1)

        # Step 5: Doctor deletes the case and reports cascade cleanly
        del_res = self.client.delete(f"/cases/{case_id}", headers=doc_headers)
        self.assertEqual(del_res.status_code, 200)
        self.assertTrue(del_res.json()["deleted"])
        self.assertEqual(self.client.get(f"/cases/{case_id}", headers=doc_headers).status_code, 404)
        self.assertEqual(len(self.client.get("/reports", headers=doc_headers).json()), 0)

    def test_04_phase3_patient_management_workflow_patch_and_report_replay(self) -> None:
        # Protected /patients requires auth
        self.assertEqual(self.client.get("/patients").status_code, 401)
        self.assertEqual(
            self.client.post("/patients", json={"patient_identifier": "PAT-ANON"}).status_code,
            401,
        )

        # Register new clinician for isolated Phase 3 flow
        reg = self.client.post(
            "/auth/register",
            json={
                "name": "Dr. Kavita Rao",
                "email": "kavita@hospital.org",
                "password": "ClinicPassword99",
                "role": "doctor",
            },
        )
        self.assertEqual(reg.status_code, 201)
        doc_h = {"Authorization": f"Bearer {reg.json()['access_token']}"}

        # Register peer doctor for RBAC cross-access check
        peer_reg = self.client.post(
            "/auth/register",
            json={
                "name": "Dr. Peer",
                "email": "peer@hospital.org",
                "password": "PeerPassword99",
                "role": "doctor",
            },
        )
        self.assertEqual(peer_reg.status_code, 201)
        peer_h = {"Authorization": f"Bearer {peer_reg.json()['access_token']}"}

        # 1. Create Patient
        p_res = self.client.post(
            "/patients",
            headers=doc_h,
            json={"patient_identifier": "TCGA-PHASE3-001", "notes": "Mammography + SVS workup"},
        )
        self.assertEqual(p_res.status_code, 201, p_res.text)
        patient_id = p_res.json()["id"]

        # Duplicate patient identifier rejected (409)
        p_dup = self.client.post(
            "/patients",
            headers=doc_h,
            json={"patient_identifier": "TCGA-PHASE3-001"},
        )
        self.assertEqual(p_dup.status_code, 409)
        self.assertEqual(p_dup.json()["error_code"], "DUPLICATE_PATIENT_IDENTIFIER")

        # Peer cannot access or delete patient
        self.assertEqual(self.client.get(f"/patients/{patient_id}", headers=peer_h).status_code, 403)
        self.assertEqual(self.client.delete(f"/patients/{patient_id}", headers=peer_h).status_code, 403)

        # Search patient
        p_list = self.client.get("/patients?search=PHASE3", headers=doc_h)
        self.assertEqual(p_list.status_code, 200)
        self.assertEqual(len(p_list.json()), 1)

        # 2. Create Case linked to patient_id
        c_res = self.client.post(
            "/cases",
            headers=doc_h,
            json={"patient_id": patient_id, "task_type": "t_stage", "notes": "Staging workup"},
        )
        self.assertEqual(c_res.status_code, 201, c_res.text)
        case_id = c_res.json()["id"]

        # 3. Run real PyTorch inference on held-out tcga_missing preset
        preset = self.client.get("/presets/tcga_missing").json()
        files = {
            f"{im['modality_key']}_file": (im["filename"], base64.b64decode(im["base64_data"]), im["content_type"])
            for im in preset["images"]
        }
        pred_res = self.client.post(
            "/predict",
            headers=doc_h,
            files=files,
            data={
                "task_type": preset["task_type"],
                "case_id": case_id,
                "rna_cnv_data": json.dumps(preset["rna_cnv_data"]),
            },
        )
        self.assertEqual(pred_res.status_code, 200, pred_res.text)
        pred_j = pred_res.json()
        report_id = pred_j["report_id"]
        self.assertIsNotNone(report_id)
        self.assertEqual(set(pred_j["missing_modalities"]), {"mammography", "ultrasound", "mri", "clinical", "ehr"})

        # 4. View Result Again via GET /reports/{report_id} (privacy-safe: no base64 images stored)
        rep_res = self.client.get(f"/reports/{report_id}", headers=doc_h)
        self.assertEqual(rep_res.status_code, 200, rep_res.text)
        rep_j = rep_res.json()
        self.assertEqual(rep_j["case_id"], case_id)
        self.assertEqual(rep_j["modalities_used"], ["histopathology", "rna_cnv"])
        self.assertEqual(set(rep_j["missing_modalities"]), {"mammography", "ultrasound", "mri", "clinical", "ehr"})
        self.assertIn("Unified7ModalityFusionNet", rep_j["model_version"])
        self.assertGreater(rep_j["latency_ms"], 0.0)
        self.assertIsNotNone(rep_j["result_summary"])
        self.assertNotIn("gradcam_overlays", rep_j["result_summary"])

        # Peer cannot view report
        self.assertEqual(self.client.get(f"/reports/{report_id}", headers=peer_h).status_code, 403)

        # 5. Update case status -> reviewed via PATCH /cases/{case_id}
        patch_res = self.client.patch(
            f"/cases/{case_id}",
            headers=doc_h,
            json={"status": "reviewed", "notes": "Reviewed in clinical tumor board"},
        )
        self.assertEqual(patch_res.status_code, 200)
        self.assertEqual(patch_res.json()["status"], "reviewed")

        # Filter cases by status & search
        filtered = self.client.get("/cases?status=reviewed&search=PHASE3", headers=doc_h)
        self.assertEqual(filtered.status_code, 200)
        self.assertEqual(len(filtered.json()), 1)

        # Patient detail shows linked case
        p_detail = self.client.get(f"/patients/{patient_id}", headers=doc_h)
        self.assertEqual(p_detail.status_code, 200)
        self.assertEqual(len(p_detail.json()["cases"]), 1)

        # 5a. Workspace Summary (real DB counts + security cache headers)
        self.assertEqual(self.client.get("/workspace/summary").status_code, 401)
        ws_res = self.client.get("/workspace/summary", headers=doc_h)
        self.assertEqual(ws_res.status_code, 200, ws_res.text)
        self.assertIn("no-store", ws_res.headers.get("cache-control", ""))
        ws_j = ws_res.json()
        self.assertEqual(ws_j["database_status"], "connected")
        self.assertEqual(ws_j["total_patients"], 1)
        self.assertEqual(ws_j["total_cases"], 1)
        self.assertEqual(ws_j["total_reports"], 1)
        self.assertEqual(ws_j["today_reports"], 1)
        self.assertGreaterEqual(len(ws_j["recent_reports"]), 1)

        # 5b. Dedicated Explainability endpoint & 2-Page Clinical PDF export (Phase 4 & 5)
        exp_res = self.client.get(f"/explainability/{report_id}", headers=doc_h)
        self.assertEqual(exp_res.status_code, 200, exp_res.text)
        exp_j = exp_res.json()
        self.assertEqual(exp_j["report_id"], report_id)
        self.assertIsNotNone(exp_j["dominant_modality"])
        self.assertIn(exp_j["patient_identifier"], exp_j["human_explanation"])
        self.assertEqual(exp_j["modalities_used"], ["histopathology", "rna_cnv"])
        self.assertEqual(set(exp_j["missing_modalities"]), {"mammography", "ultrasound", "mri", "clinical", "ehr"})
        self.assertEqual(len(exp_j["tabular_attributions"]), 1)
        self.assertEqual(self.client.get(f"/explainability/{report_id}", headers=peer_h).status_code, 403)
        self.assertEqual(self.client.get("/explainability/nonexistent-rep", headers=doc_h).status_code, 404)

        pdf_res = self.client.get(f"/reports/{report_id}/pdf", headers=doc_h)
        self.assertEqual(pdf_res.status_code, 200)
        self.assertEqual(pdf_res.headers.get("content-type"), "application/pdf")
        self.assertTrue(pdf_res.content.startswith(b"%PDF-1."), "Expected valid PDF binary header")
        self.assertGreaterEqual(pdf_res.content.count(b"/Type /Page"), 2, "Expected 2-page PDF document")
        self.assertIn("MammoSense_Report_", pdf_res.headers.get("content-disposition", ""))
        self.assertEqual(self.client.get(f"/reports/{report_id}/pdf", headers=peer_h).status_code, 403)

        # Verify demo_mode=true returns live inference WITHOUT polluting user DB records
        demo_res = self.client.post(
            "/predict",
            headers=doc_h,
            files=files,
            data={
                "task_type": preset["task_type"],
                "demo_mode": "true",
                "rna_cnv_data": json.dumps(preset["rna_cnv_data"]),
            },
        )
        self.assertEqual(demo_res.status_code, 200, demo_res.text)
        self.assertIsNone(demo_res.json()["report_id"])
        self.assertEqual(len(self.client.get("/reports", headers=doc_h).json()), 1)

        # 6. Delete Patient cascades case & reports cleanly
        del_p = self.client.delete(f"/patients/{patient_id}", headers=doc_h)
        self.assertEqual(del_p.status_code, 200)
        self.assertTrue(del_p.json()["deleted"])
        self.assertEqual(self.client.get(f"/cases/{case_id}", headers=doc_h).status_code, 404)
        self.assertEqual(self.client.get(f"/reports/{report_id}", headers=doc_h).status_code, 404)
