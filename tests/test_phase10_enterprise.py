"""Automated Phase 10 tests: Observability, Monitoring, Admin RBAC, MLOps, Error Trace, API Versioning & Security."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.core.config import get_settings
from backend.app.database.session import reset_initialized_cache
from backend.app.main import app
from backend.app.utils.validators import safe_resolve_under_root, sanitize_text_input

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class Phase10EnterpriseTests(unittest.TestCase):
    """Verify Production Observability, Admin Control Plane, MLOps Registry, Security & Versioning."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._prev_db_url = os.environ.get("MAMMOSENSE_DATABASE_URL")
        cls._tmp_dir = tempfile.TemporaryDirectory()
        cls._db_path = Path(cls._tmp_dir.name) / "test_phase10_ops.db"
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

    def test_system_status_and_api_versioning_headers(self) -> None:
        r_sys = self.client.get("/system/status")
        self.assertEqual(r_sys.status_code, 200)
        st = r_sys.json()
        for key in ("deployment_version", "environment", "database_version", "storage_total_gb", "queue_depth", "cache_status", "last_restart"):
            self.assertIn(key, st)

        r_v1 = self.client.get("/api/v1/health")
        self.assertEqual(r_v1.status_code, 200)
        self.assertEqual(r_v1.headers.get("X-API-Version"), "v1")
        self.assertEqual(r_v1.headers.get("X-XSS-Protection"), "1; mode=block")
        self.assertIsNotNone(r_v1.headers.get("Permissions-Policy"))

        r_v2 = self.client.get("/api/v2/capabilities")
        self.assertEqual(r_v2.status_code, 200)
        self.assertEqual(r_v2.headers.get("X-API-Version"), "v2")
        self.assertIn("v2", r_v2.json()["supported_versions"])

    def test_structured_error_management_payload(self) -> None:
        r_err = self.client.get("/presets/unknown_preset_xyz")
        self.assertEqual(r_err.status_code, 404)
        body = r_err.json()
        for key in ("detail", "error_code", "status_code", "path", "request_id", "trace_id", "timestamp", "user_message", "developer_details", "recovery_suggestion"):
            self.assertIn(key, body)
        self.assertEqual(body["trace_id"], body["request_id"])

    def test_security_hardening_password_policy_xss_and_path_traversal(self) -> None:
        weak = self.client.post(
            "/auth/register",
            json={"name": "Weak Test", "email": "weak_p10@example.com", "password": "alllowercase", "role": "doctor"},
        )
        self.assertEqual(weak.status_code, 422)
        self.assertEqual(weak.json()["error_code"], "WEAK_PASSWORD")

        clean = sanitize_text_input("<script>alert(1)</script> clinical note\x00")
        self.assertNotIn("<script>", clean or "")
        self.assertNotIn("\x00", clean or "")

        from backend.app.core.exceptions import PayloadValidationError

        with self.assertRaises(PayloadValidationError):
            safe_resolve_under_root(PROJECT_ROOT, "../../etc/passwd")

    def test_admin_rbac_logs_monitoring_and_mlops(self) -> None:
        reg_doc = self.client.post(
            "/auth/register",
            json={"name": "Doctor P10", "email": "doc_p10@example.com", "password": "Password123", "role": "doctor"},
        )
        self.assertEqual(reg_doc.status_code, 201)
        tok_doc = reg_doc.json()["access_token"]

        reg_adm = self.client.post(
            "/auth/register",
            json={"name": "Admin P10", "email": "adm_p10@example.com", "password": "Password123", "role": "admin"},
        )
        self.assertEqual(reg_adm.status_code, 201)
        tok_adm = reg_adm.json()["access_token"]

        # Doctor can view Monitoring, MUST be blocked from Admin & Logs (403)
        r_mon_doc = self.client.get("/monitoring/metrics", headers={"Authorization": f"Bearer {tok_doc}"})
        self.assertEqual(r_mon_doc.status_code, 200)
        self.assertGreaterEqual(r_mon_doc.json()["total_requests"], 1)

        self.assertEqual(self.client.get("/logs", headers={"Authorization": f"Bearer {tok_doc}"}).status_code, 403)
        self.assertEqual(self.client.get("/admin/overview", headers={"Authorization": f"Bearer {tok_doc}"}).status_code, 403)

        # Admin succeeds on Logs, Admin Overview, Export CSV & MLOps Switch Preview
        r_logs = self.client.get("/logs?limit=25", headers={"Authorization": f"Bearer {tok_adm}"})
        self.assertEqual(r_logs.status_code, 200)
        self.assertGreaterEqual(r_logs.json()["total_logs"], 1)

        r_adm = self.client.get("/admin/overview", headers={"Authorization": f"Bearer {tok_adm}"})
        self.assertEqual(r_adm.status_code, 200)
        self.assertGreaterEqual(r_adm.json()["total_users"], 2)

        r_csv = self.client.get("/admin/export", headers={"Authorization": f"Bearer {tok_adm}"})
        self.assertEqual(r_csv.status_code, 200)
        self.assertIn("text/csv", r_csv.headers["content-type"])
        self.assertIn("record_type,id,created_at", r_csv.text)

        # MLOps Registry
        r_reg = self.client.get("/mlops/registry")
        self.assertEqual(r_reg.status_code, 200)
        reg_js = r_reg.json()
        self.assertEqual(reg_js["active_model_id"], "proposed_7mod")
        self.assertGreaterEqual(len(reg_js["models"]), 10)
        self.assertEqual(len(reg_js["models"][0]["sha256_hash"]), 64)

        r_prev = self.client.post(
            "/mlops/switch-preview",
            headers={"Authorization": f"Bearer {tok_adm}"},
            json={"target_model_id": "proposed_7mod"},
        )
        self.assertEqual(r_prev.status_code, 200)
        self.assertTrue(r_prev.json()["valid_target"])
        self.assertFalse(r_prev.json()["live_hot_swap_enabled"])

    def test_frontend_and_ops_assets_present(self) -> None:
        for rel in (
            "frontend/src/pages/MonitoringPage.tsx",
            "frontend/src/pages/AdminDashboardPage.tsx",
            "frontend/src/pages/LogsPage.tsx",
            "frontend/src/pages/MLOpsPage.tsx",
            "frontend/src/pages/NotFoundPage.tsx",
            ".github/workflows/ci.yml",
            "docs/operations/BACKUP_AND_RECOVERY.md",
        ):
            self.assertTrue((PROJECT_ROOT / rel).is_file(), f"Missing Phase 10 asset: {rel}")


if __name__ == "__main__":
    unittest.main()
