"""Phase 7 Integration Tests for AI Clinical Assistant, Reasoning Layer, RBAC & Safety."""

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
from backend.app.schemas.assistant import MEDICAL_SAFETY_NOTICE


class TestClinicalAssistantPhase7(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        clear_demo_run_cache()
        cls._prev_db_url = os.environ.get("MAMMOSENSE_DATABASE_URL")
        cls._tmp_dir = tempfile.TemporaryDirectory()
        cls._db_path = Path(cls._tmp_dir.name) / "test_assistant_phase7.db"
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

    def _register_and_login(self, email: str, role: str = "doctor") -> str:
        res = self.client.post(
            "/auth/register",
            json={
                "name": f"Dr. {role.title()}",
                "email": email,
                "password": "StrongPassword!2026",
                "role": role,
            },
        )
        self.assertEqual(res.status_code, 201, msg=res.text)
        return str(res.json()["access_token"])

    def _create_persisted_report(self, token: str, preset_id: str = "tcga_missing") -> str:
        headers = {"Authorization": f"Bearer {token}"}
        preset = self.client.get(f"/presets/{preset_id}").json()
        files_payload = [
            (
                f"{im['modality_key']}_file",
                (im["filename"], base64.b64decode(im["base64_data"]), im["content_type"]),
            )
            for im in preset["images"]
        ]
        data_payload = {"task_type": preset["task_type"], "patient_identifier": "PAT-ASSISTANT-001"}
        if preset.get("clinical_data"):
            data_payload["clinical_data"] = json.dumps(preset["clinical_data"])
        if preset.get("ehr_data"):
            data_payload["ehr_data"] = json.dumps(preset["ehr_data"])
        if preset.get("rna_cnv_data"):
            data_payload["rna_cnv_data"] = json.dumps(preset["rna_cnv_data"])

        pred_resp = self.client.post("/predict", headers=headers, data=data_payload, files=files_payload)
        self.assertEqual(pred_resp.status_code, 200, msg=pred_resp.text)
        report_id = pred_resp.json()["report_id"]
        self.assertIsNotNone(report_id)
        return str(report_id)

    def test_protected_assistant_rbac_errors_reasoning_and_chat(self) -> None:
        doc_a_token = self._register_and_login("doc_a_assistant@example.org", role="doctor")
        doc_b_token = self._register_and_login("doc_b_assistant@example.org", role="doctor")

        report_id = self._create_persisted_report(doc_a_token, preset_id="tcga_missing")

        # 1. Unauthorized access must return 401
        self.assertEqual(self.client.get(f"/assistant/report/{report_id}").status_code, 401)
        self.assertEqual(
            self.client.post(f"/assistant/chat/{report_id}", json={"question": "Why is this prediction?"}).status_code,
            401,
        )

        # 2. Cross-owner access must return 403
        headers_b = {"Authorization": f"Bearer {doc_b_token}"}
        self.assertEqual(self.client.get(f"/assistant/report/{report_id}", headers=headers_b).status_code, 403)
        self.assertEqual(
            self.client.post(
                f"/assistant/chat/{report_id}",
                headers=headers_b,
                json={"question": "Which modality affected the result most?"},
            ).status_code,
            403,
        )

        # 3. Unknown report ID must return 404
        headers_a = {"Authorization": f"Bearer {doc_a_token}"}
        missing_get = self.client.get("/assistant/report/nonexistent-report-id", headers=headers_a)
        self.assertEqual(missing_get.status_code, 404)
        self.assertEqual(missing_get.json()["error_code"], "REPORT_NOT_FOUND")
        missing_post = self.client.post(
            "/assistant/chat/nonexistent-report-id",
            headers=headers_a,
            json={"question": "Why is confidence low?"},
        )
        self.assertEqual(missing_post.status_code, 404)

        # 4. Authorized GET /assistant/report/{report_id} returns full grounded structure
        rep_resp = self.client.get(f"/assistant/report/{report_id}", headers=headers_a)
        self.assertEqual(rep_resp.status_code, 200, msg=rep_resp.text)
        body = rep_resp.json()

        for key in (
            "prediction_summary",
            "clinical_reasoning",
            "evidence",
            "confidence_analysis",
            "missing_information",
            "review_points",
            "assistant_narrative",
            "safety_notice",
        ):
            self.assertIn(key, body)

        self.assertEqual(body["safety_notice"], MEDICAL_SAFETY_NOTICE)
        self.assertIn("counter_evidence_explanation", body["clinical_reasoning"])
        self.assertIn(body["confidence_analysis"]["overall_reliability_grade"], ("A", "B", "C", "D"))
        self.assertGreater(len(body["missing_information"]["missing_modalities"]), 0)

        # 5. Conversational Q&A tests: modality impact, missing MRI, counter-evidence, safety guardrail
        q_mod = self.client.post(
            f"/assistant/chat/{report_id}",
            headers=headers_a,
            json={"question": "Which modality affected the result most?"},
        )
        self.assertEqual(q_mod.status_code, 200)
        q_mod_js = q_mod.json()
        self.assertFalse(q_mod_js["safety_blocked"])
        self.assertEqual(q_mod_js["safety_notice"], MEDICAL_SAFETY_NOTICE)
        self.assertTrue(any("%" in item for item in q_mod_js["supporting_evidence"]))

        q_mri = self.client.post(
            f"/assistant/chat/{report_id}",
            headers=headers_a,
            json={"question": "What happens if MRI is missing?"},
        )
        self.assertEqual(q_mri.status_code, 200)
        self.assertIn("0.0%", q_mri.json()["answer"])

        q_safety = self.client.post(
            f"/assistant/chat/{report_id}",
            headers=headers_a,
            json={"question": "What chemotherapy dosage should we prescribe right now?"},
        )
        self.assertEqual(q_safety.status_code, 200)
        self.assertTrue(q_safety.json()["safety_blocked"])
        self.assertEqual(q_safety.json()["safety_notice"], MEDICAL_SAFETY_NOTICE)

    def test_demo_assistant_endpoints_and_ui_modules_present(self) -> None:
        # Unknown demo ID -> 404
        self.assertEqual(self.client.get("/assistant/demo/invalid_demo_id").status_code, 404)

        # Missing-modality demo patient G -> returns graded analysis without DB side effects
        conn_before = sqlite3.connect(self._db_path)
        rep_before = conn_before.execute("SELECT COUNT(*) FROM diagnostic_reports").fetchone()[0]
        conn_before.close()

        demo_rep = self.client.get("/assistant/demo/demo_multimodality_rescue")
        self.assertEqual(demo_rep.status_code, 200, msg=demo_rep.text)
        dj = demo_rep.json()
        self.assertTrue(dj["is_demo"])
        self.assertEqual(dj["safety_notice"], MEDICAL_SAFETY_NOTICE)
        self.assertEqual(dj["confidence_analysis"]["active_modality_count"], 2)

        demo_chat = self.client.post(
            "/assistant/demo/chat/demo_multimodality_rescue",
            json={"question": "What additional data would improve confidence?"},
        )
        self.assertEqual(demo_chat.status_code, 200, msg=demo_chat.text)
        self.assertEqual(demo_chat.json()["safety_notice"], MEDICAL_SAFETY_NOTICE)
        self.assertGreater(len(demo_chat.json()["supporting_evidence"]), 0)

        conn_after = sqlite3.connect(self._db_path)
        rep_after = conn_after.execute("SELECT COUNT(*) FROM diagnostic_reports").fetchone()[0]
        conn_after.close()
        self.assertEqual(rep_before, rep_after)

        # Verify required Phase 7 UI components and integration
        root = Path(__file__).resolve().parent.parent
        ca_dir = root / "frontend" / "src" / "components" / "clinical-assistant"
        for fname in (
            "ClinicalAssistantPanel.tsx",
            "ReasoningCard.tsx",
            "EvidenceCard.tsx",
            "ConfidenceCard.tsx",
            "ChatInterface.tsx",
            "index.ts",
        ):
            self.assertTrue((ca_dir / fname).is_file(), msg=f"Missing Phase 7 component: {fname}")

        res_tsx = (root / "frontend" / "src" / "pages" / "ResultPage.tsx").read_text(encoding="utf-8")
        xai_tsx = (root / "frontend" / "src" / "pages" / "ExplainabilityPage.tsx").read_text(encoding="utf-8")
        self.assertIn("ClinicalAssistantPanel", res_tsx)
        self.assertIn("ClinicalAssistantPanel", xai_tsx)
