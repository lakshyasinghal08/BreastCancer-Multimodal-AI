"""Automated Phase 11 tests: Multi-Tenant Enterprise Hospital SaaS, Roles, Workflow & Audit Trail."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.core.config import get_settings
from backend.app.database.session import reset_initialized_cache
from backend.app.main import app

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class EnterpriseHospitalSaaSTests(unittest.TestCase):
    """Verify multi-tenant organization isolation, healthcare RBAC, workflow lifecycle, collaboration & audit."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._prev_db_url = os.environ.get("MAMMOSENSE_DATABASE_URL")
        cls._tmp_dir = tempfile.TemporaryDirectory()
        cls._db_path = Path(cls._tmp_dir.name) / "test_enterprise_saas.db"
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

    def test_multi_tenant_isolation_departments_and_invites(self) -> None:
        # Register Hospital A Admin (auto-provisions isolated Organization A)
        r_a = self.client.post(
            "/auth/register",
            json={
                "name": "Admin Hospital A",
                "email": "admin_a@hospa.org",
                "password": "Password123",
                "role": "org_admin",
                "organization_name": "Hospital A Oncology",
                "hospital_code": "HOSPA-01",
            },
        )
        self.assertEqual(r_a.status_code, 201)
        tok_a = r_a.json()["access_token"]
        org_a_id = r_a.json()["user"]["organization_id"]
        self.assertNotEqual(org_a_id, "org-default")

        # Register Hospital B Admin (auto-provisions isolated Organization B)
        r_b = self.client.post(
            "/auth/register",
            json={
                "name": "Admin Hospital B",
                "email": "admin_b@hospb.org",
                "password": "Password123",
                "role": "org_admin",
                "organization_name": "Hospital B Radiology",
                "hospital_code": "HOSPB-01",
            },
        )
        self.assertEqual(r_b.status_code, 201)
        tok_b = r_b.json()["access_token"]
        org_b_id = r_b.json()["user"]["organization_id"]
        self.assertNotEqual(org_a_id, org_b_id)

        # Hospital A invites a Radiologist & creates a custom Department
        dept_resp = self.client.post(
            "/departments",
            headers={"Authorization": f"Bearer {tok_a}"},
            json={"name": "Breast MRI Unit", "description": "3T DCE-MRI Diagnostics"},
        )
        self.assertEqual(dept_resp.status_code, 201)
        dept_id = dept_resp.json()["id"]

        inv_rad = self.client.post(
            "/users/invite",
            headers={"Authorization": f"Bearer {tok_a}"},
            json={
                "name": "Dr. Rad A",
                "email": "rad_a@hospa.org",
                "password": "Password123",
                "role": "radiologist",
                "department_id": dept_id,
            },
        )
        self.assertEqual(inv_rad.status_code, 201)
        rad_id = inv_rad.json()["id"]
        self.assertEqual(inv_rad.json()["organization_id"], org_a_id)

        # Assign member and check department stats
        asg_dept = self.client.post(
            f"/departments/{dept_id}/members",
            headers={"Authorization": f"Bearer {tok_a}"},
            json={"user_id": rad_id},
        )
        self.assertEqual(asg_dept.status_code, 200)
        self.assertEqual(asg_dept.json()["member_count"], 1)

        # Hospital A creates patient + case
        p_resp = self.client.post(
            "/patients",
            headers={"Authorization": f"Bearer {tok_a}"},
            json={"patient_identifier": "HOSP-A-PAT-001", "department_id": dept_id},
        )
        self.assertEqual(p_resp.status_code, 201)
        pat_id = p_resp.json()["id"]

        c_resp = self.client.post(
            "/cases",
            headers={"Authorization": f"Bearer {tok_a}"},
            json={"patient_id": pat_id, "task_type": "diagnosis", "notes": "BI-RADS 4 workup"},
        )
        self.assertEqual(c_resp.status_code, 201)
        case_id = c_resp.json()["id"]

        # STRICT ISOLATION CHECK: Hospital B Admin MUST be blocked (403) from Hospital A org, patient, case, audit logs
        for method, path in (
            ("GET", f"/organizations/{org_a_id}"),
            ("GET", f"/patients/{pat_id}"),
            ("GET", f"/cases/{case_id}"),
            ("GET", f"/cases/{case_id}/notes"),
            ("GET", f"/cases/{case_id}/comments"),
            ("GET", f"/cases/{case_id}/timeline"),
        ):
            r_iso = self.client.request(method, path, headers={"Authorization": f"Bearer {tok_b}"})
            self.assertEqual(r_iso.status_code, 403, f"Expected 403 on {method} {path}, got {r_iso.status_code}")

        # Hospital B lists cases/patients -> sees zero from Hospital A
        b_cases = self.client.get("/cases", headers={"Authorization": f"Bearer {tok_b}"}).json()
        self.assertFalse(any(c["id"] == case_id for c in b_cases))

    def test_roles_permissions_workflow_collaboration_and_audit(self) -> None:
        # Super Admin inspects matrix + Nurse & Radiologist RBAC
        sup_reg = self.client.post(
            "/auth/register",
            json={"name": "Super Admin", "email": "super@platform.org", "password": "Password123", "role": "super_admin"},
        )
        self.assertEqual(sup_reg.status_code, 201)
        tok_sup = sup_reg.json()["access_token"]

        org_resp = self.client.post(
            "/organizations",
            headers={"Authorization": f"Bearer {tok_sup}"},
            json={"name": "City Cancer Center", "hospital_code": "CCC-99", "org_type": "hospital"},
        )
        self.assertEqual(org_resp.status_code, 201)
        org_id = org_resp.json()["id"]

        # Register Doctor, Radiologist, Nurse, and Demo User inside CCC-99
        def _reg_org(name: str, email: str, role: str) -> dict:
            r = self.client.post(
                "/auth/register",
                json={
                    "name": name,
                    "email": email,
                    "password": "Password123",
                    "role": role,
                    "organization_id": org_id,
                },
            )
            self.assertEqual(r.status_code, 201, r.text)
            return r.json()

        doc = _reg_org("Dr. Doc", "doc_ccc@ccc.org", "doctor")
        rad = _reg_org("Dr. Rad", "rad_ccc@ccc.org", "radiologist")
        nurse = _reg_org("Nurse Care", "nurse_ccc@ccc.org", "nurse")
        demo_u = _reg_org("Demo Eval", "demo_ccc@ccc.org", "demo_user")

        tok_doc, tok_rad, tok_nurse, tok_demo = (
            doc["access_token"],
            rad["access_token"],
            nurse["access_token"],
            demo_u["access_token"],
        )

        # Demo user blocked from patient creation & enterprise workspace (403)
        self.assertEqual(
            self.client.post("/patients", headers={"Authorization": f"Bearer {tok_demo}"}, json={"patient_identifier": "X-1"}).status_code,
            403,
        )
        self.assertEqual(
            self.client.get("/workspace/enterprise", headers={"Authorization": f"Bearer {tok_demo}"}).status_code,
            403,
        )

        # Nurse can create case & add note, CANNOT approve case or invite users
        c_res = self.client.post(
            "/cases",
            headers={"Authorization": f"Bearer {tok_nurse}"},
            json={"patient_identifier": "CCC-PT-10", "task_type": "t_stage"},
        )
        self.assertEqual(c_res.status_code, 201)
        case_id = c_res.json()["id"]

        self.assertEqual(
            self.client.post(
                f"/cases/{case_id}/review",
                headers={"Authorization": f"Bearer {tok_nurse}"},
                json={"decision": "approved", "review_notes": "Attempt"},
            ).status_code,
            403,
        )
        self.assertEqual(
            self.client.post(
                "/users/invite",
                headers={"Authorization": f"Bearer {tok_doc}"},
                json={"name": "Invited Nurse", "email": "x@ccc.org", "password": "Password123", "role": "nurse"},
            ).status_code,
            403,
        )

        # Doctor assigns case to Radiologist -> Radiologist sees it, adds note, mentions Doctor, approves case
        # Wait: first allow doctor to access Nurse's case within same org via assignment by SuperAdmin/OrgAdmin or doc creates & assigns!
        asg = self.client.post(
            f"/cases/{case_id}/assign",
            headers={"Authorization": f"Bearer {tok_sup}"},
            json={"assigned_to_user_id": rad["user"]["id"], "role_focus": "radiologist", "notes": "Please review MRI findings"},
        )
        self.assertEqual(asg.status_code, 200)
        self.assertEqual(asg.json()["workflow_stage"], "ASSIGNED")

        # Radiologist workspace shows assigned case & notification
        ws_rad = self.client.get("/workspace/enterprise", headers={"Authorization": f"Bearer {tok_rad}"})
        self.assertEqual(ws_rad.status_code, 200)
        self.assertGreaterEqual(ws_rad.json()["unread_notifications_count"], 1)
        self.assertTrue(any(c["id"] == case_id for c in ws_rad.json()["assigned_cases"]))

        # Radiologist adds radiology note (v1), posts @mention comment, and approves case
        n1 = self.client.post(
            f"/cases/{case_id}/notes",
            headers={"Authorization": f"Bearer {tok_rad}"},
            json={"note_type": "radiology", "content": "Suspicious irregular margin in left upper outer quadrant.", "visibility": "organization"},
        )
        self.assertEqual(n1.status_code, 201)
        self.assertEqual(n1.json()["version"], 1)

        cm = self.client.post(
            f"/cases/{case_id}/comments",
            headers={"Authorization": f"Bearer {tok_rad}"},
            json={"content": "Reviewed. Imaging confirms suspicious region.", "mentions": ["doc_ccc@ccc.org"]},
        )
        self.assertEqual(cm.status_code, 201)

        rev = self.client.post(
            f"/cases/{case_id}/review",
            headers={"Authorization": f"Bearer {tok_rad}"},
            json={"decision": "approved", "review_notes": "Imaging correlation approved."},
        )
        self.assertEqual(rev.status_code, 200)
        self.assertEqual(rev.json()["workflow_stage"], "APPROVED")

        # Chronological timeline captures Created -> Assigned -> Note -> Comment -> Approved
        tl = self.client.get(f"/cases/{case_id}/timeline", headers={"Authorization": f"Bearer {tok_rad}"})
        self.assertEqual(tl.status_code, 200)
        ev_types = [e["event_type"] for e in tl.json()]
        for expected in ("CASE_CREATED", "CASE_ASSIGNED", "NOTE_ADDED", "COMMENT_POSTED", "CASE_APPROVED"):
            self.assertIn(expected, ev_types)

        # Doctor notified via @mention
        notifs_doc = self.client.get("/notifications", headers={"Authorization": f"Bearer {tok_doc}"}).json()
        self.assertGreaterEqual(len(notifs_doc), 1)
        self.client.post(f"/notifications/{notifs_doc[0]['id']}/read", headers={"Authorization": f"Bearer {tok_doc}"})

        # Dynamic Permission Matrix check & update
        mat = self.client.get("/permissions", headers={"Authorization": f"Bearer {tok_sup}"})
        self.assertEqual(mat.status_code, 200)
        self.assertIn("VIEW_PATIENT", mat.json()["all_permissions"])
        upd = self.client.post(
            "/permissions/update",
            headers={"Authorization": f"Bearer {tok_sup}"},
            json={"role": "researcher", "permissions": ["VIEW_RESEARCH", "VIEW_DEMO", "VIEW_PATIENT"]},
        )
        self.assertEqual(upd.status_code, 200)

        # Audit Logs verify sensitive actions recorded
        aud = self.client.get(f"/audit/logs?organization_id={org_id}", headers={"Authorization": f"Bearer {tok_sup}"})
        self.assertEqual(aud.status_code, 200)
        actions = {a["action"] for a in aud.json()}
        for act in ("CASE_CREATED", "CASE_ASSIGNED", "CLINICAL_NOTE_ADDED", "CASE_COMMENT_ADDED", "CASE_APPROVED"):
            self.assertIn(act, actions)

    def test_frontend_enterprise_modules_and_routes_present(self) -> None:
        required_files = (
            "frontend/src/features/organization/OrganizationDashboardPage.tsx",
            "frontend/src/features/organization/DepartmentsPage.tsx",
            "frontend/src/features/organization/UserManagementPage.tsx",
            "frontend/src/features/organization/RolePermissionsPage.tsx",
            "frontend/src/features/audit/EnterpriseAuditDashboardPage.tsx",
            "frontend/src/features/workflow/CaseWorkflowPanel.tsx",
            "frontend/src/features/collaboration/CollaborationPanel.tsx",
        )
        for rel in required_files:
            self.assertTrue((PROJECT_ROOT / rel).is_file(), f"Missing frontend file: {rel}")

        app_tsx = (PROJECT_ROOT / "frontend/src/App.tsx").read_text(encoding="utf-8")
        for route in ("/organization", "/departments", "/users", "/roles", "/audit"):
            self.assertIn(route, app_tsx)
