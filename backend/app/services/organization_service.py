"""Multi-Tenant Organization, Department, User Invite & Isolation Service."""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from ..auth.security import hash_password
from ..core.config import get_settings
from ..core.exceptions import MammoSenseAPIError, PayloadValidationError, ResourceNotFoundError
from ..database.models import User, UserRepository


class OrganizationService:
    """Handles hospital/organization creation, tenant isolation, departments, and invited users."""

    @staticmethod
    def assert_org_access(actor: User, target_org_id: str) -> None:
        if actor.role.lower() == "super_admin":
            return
        if actor.organization_id != target_org_id:
            raise MammoSenseAPIError(
                detail="Cross-organization data access is strictly prohibited.",
                status_code=403,
                error_code="TENANT_ISOLATION_VIOLATION",
            )

    @staticmethod
    def _org_stats(conn: sqlite3.Connection, org_id: str) -> Dict[str, int]:
        def _count(sql: str) -> int:
            r = conn.execute(sql, (org_id,)).fetchone()
            return int(r[0]) if r else 0

        return {
            "users_count": _count("SELECT COUNT(*) FROM users WHERE organization_id = ?"),
            "departments_count": _count("SELECT COUNT(*) FROM departments WHERE organization_id = ?"),
            "patients_count": _count("SELECT COUNT(*) FROM patients WHERE organization_id = ?"),
            "cases_count": _count("SELECT COUNT(*) FROM clinical_cases WHERE organization_id = ?"),
            "reports_count": _count("SELECT COUNT(*) FROM diagnostic_reports WHERE organization_id = ?"),
        }

    @staticmethod
    def _row_to_org_dict(conn: sqlite3.Connection, row: sqlite3.Row) -> Dict[str, Any]:
        oid = str(row["id"])
        stats = OrganizationService._org_stats(conn, oid)
        return {
            "id": oid,
            "name": str(row["name"]),
            "org_type": str(row["org_type"]),
            "hospital_code": str(row["hospital_code"]),
            "address": str(row["address"]) if row["address"] else None,
            "contact_info": str(row["contact_info"]) if row["contact_info"] else None,
            "status": str(row["status"]),
            "subscription_plan": str(row["subscription_plan"]),
            "created_by": str(row["created_by"]) if row["created_by"] else None,
            "created_at": str(row["created_at"]),
            **stats,
        }

    @staticmethod
    def create_organization(
        conn: sqlite3.Connection,
        *,
        name: str,
        org_type: str,
        hospital_code: str,
        address: Optional[str],
        contact_info: Optional[str],
        subscription_plan: str,
        created_by: Optional[str],
    ) -> Dict[str, Any]:
        code_clean = hospital_code.strip().upper()
        existing = conn.execute("SELECT id FROM organizations WHERE hospital_code = ?", (code_clean,)).fetchone()
        if existing is not None:
            raise MammoSenseAPIError(
                detail=f"Hospital code {code_clean!r} is already registered.",
                status_code=409,
                error_code="HOSPITAL_CODE_EXISTS",
            )
        org_id = f"org-{uuid.uuid4().hex[:12]}"
        now_iso = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """
            INSERT INTO organizations (
                id, name, org_type, hospital_code, address, contact_info,
                status, subscription_plan, created_by, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'active', ?, ?, ?)
            """,
            (
                org_id,
                name.strip(),
                org_type.strip().lower(),
                code_clean,
                address.strip() if address and address.strip() else None,
                contact_info.strip() if contact_info and contact_info.strip() else None,
                subscription_plan.strip() or "enterprise",
                created_by,
                now_iso,
            ),
        )
        # Seed default clinical departments for every new hospital
        for dept_name, dept_desc in (
            ("Radiology", "Diagnostic Mammography, Ultrasound & Breast MRI"),
            ("Oncology", "Multidisciplinary Medical & Surgical Oncology"),
            ("Pathology", "Histopathology Whole-Slide & Cytologic Review"),
        ):
            conn.execute(
                """
                INSERT OR IGNORE INTO departments (id, organization_id, name, head_user_id, description, created_at)
                VALUES (?, ?, ?, NULL, ?, ?)
                """,
                (f"dept-{uuid.uuid4().hex[:12]}", org_id, dept_name, dept_desc, now_iso),
            )
        return OrganizationService.get_organization(conn, org_id)

    @staticmethod
    def list_organizations(conn: sqlite3.Connection, actor: User) -> List[Dict[str, Any]]:
        if actor.role.lower() == "super_admin":
            rows = conn.execute("SELECT * FROM organizations ORDER BY created_at DESC").fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM organizations WHERE id = ? ORDER BY created_at DESC",
                (actor.organization_id,),
            ).fetchall()
        return [OrganizationService._row_to_org_dict(conn, r) for r in rows]

    @staticmethod
    def get_organization(conn: sqlite3.Connection, org_id: str) -> Dict[str, Any]:
        row = conn.execute("SELECT * FROM organizations WHERE id = ?", (org_id,)).fetchone()
        if row is None:
            raise ResourceNotFoundError(f"Organization {org_id!r} not found.", error_code="ORGANIZATION_NOT_FOUND")
        return OrganizationService._row_to_org_dict(conn, row)

    @staticmethod
    def update_organization(
        conn: sqlite3.Connection,
        *,
        org_id: str,
        status: Optional[str] = None,
        subscription_plan: Optional[str] = None,
        address: Optional[str] = None,
        contact_info: Optional[str] = None,
    ) -> Dict[str, Any]:
        OrganizationService.get_organization(conn, org_id)
        updates: List[str] = []
        params: List[Any] = []
        if status is not None:
            updates.append("status = ?")
            params.append(status.strip().lower())
        if subscription_plan is not None:
            updates.append("subscription_plan = ?")
            params.append(subscription_plan.strip())
        if address is not None:
            updates.append("address = ?")
            params.append(address.strip() or None)
        if contact_info is not None:
            updates.append("contact_info = ?")
            params.append(contact_info.strip() or None)
        if updates:
            params.append(org_id)
            conn.execute(f"UPDATE organizations SET {', '.join(updates)} WHERE id = ?", tuple(params))
        return OrganizationService.get_organization(conn, org_id)

    @staticmethod
    def create_department(
        conn: sqlite3.Connection,
        *,
        organization_id: str,
        name: str,
        head_user_id: Optional[str],
        description: Optional[str],
    ) -> Dict[str, Any]:
        OrganizationService.get_organization(conn, organization_id)
        clean_name = name.strip()
        dup = conn.execute(
            "SELECT id FROM departments WHERE organization_id = ? AND LOWER(name) = ?",
            (organization_id, clean_name.lower()),
        ).fetchone()
        if dup is not None:
            raise MammoSenseAPIError(
                detail=f"Department {clean_name!r} already exists in this organization.",
                status_code=409,
                error_code="DEPARTMENT_EXISTS",
            )
        if head_user_id:
            head_u = UserRepository.get_by_id(conn, head_user_id)
            if head_u is None or head_u.organization_id != organization_id:
                raise PayloadValidationError("Department head must belong to the same organization.", status_code=422)
        dept_id = f"dept-{uuid.uuid4().hex[:12]}"
        now_iso = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """
            INSERT INTO departments (id, organization_id, name, head_user_id, description, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (dept_id, organization_id, clean_name, head_user_id, description.strip() if description else None, now_iso),
        )
        if head_user_id:
            conn.execute(
                "INSERT OR IGNORE INTO department_members (department_id, user_id, assigned_at) VALUES (?, ?, ?)",
                (dept_id, head_user_id, now_iso),
            )
        return OrganizationService.get_department(conn, dept_id)

    @staticmethod
    def get_department(conn: sqlite3.Connection, dept_id: str) -> Dict[str, Any]:
        r = conn.execute("SELECT * FROM departments WHERE id = ?", (dept_id,)).fetchone()
        if r is None:
            raise ResourceNotFoundError(f"Department {dept_id!r} not found.", error_code="DEPARTMENT_NOT_FOUND")
        head_name = None
        if r["head_user_id"]:
            hu = UserRepository.get_by_id(conn, str(r["head_user_id"]))
            head_name = hu.name if hu else None
        member_rows = conn.execute(
            """
            SELECT u.id, u.name, u.email, u.role
            FROM department_members dm
            JOIN users u ON u.id = dm.user_id
            WHERE dm.department_id = ?
            ORDER BY u.name ASC
            """,
            (dept_id,),
        ).fetchall()
        case_cnt = conn.execute("SELECT COUNT(*) FROM clinical_cases WHERE department_id = ?", (dept_id,)).fetchone()
        pat_cnt = conn.execute("SELECT COUNT(*) FROM patients WHERE department_id = ?", (dept_id,)).fetchone()
        return {
            "id": str(r["id"]),
            "organization_id": str(r["organization_id"]),
            "name": str(r["name"]),
            "head_user_id": str(r["head_user_id"]) if r["head_user_id"] else None,
            "head_user_name": head_name,
            "description": str(r["description"]) if r["description"] else None,
            "created_at": str(r["created_at"]),
            "member_count": len(member_rows),
            "case_count": int(case_cnt[0]) if case_cnt else 0,
            "patient_count": int(pat_cnt[0]) if pat_cnt else 0,
            "members": [dict(m) for m in member_rows],
        }

    @staticmethod
    def list_departments(conn: sqlite3.Connection, actor: User, organization_id: Optional[str] = None) -> List[Dict[str, Any]]:
        target_org = organization_id if (actor.role.lower() == "super_admin" and organization_id) else actor.organization_id
        rows = conn.execute(
            "SELECT id FROM departments WHERE organization_id = ? ORDER BY name ASC",
            (target_org,),
        ).fetchall()
        return [OrganizationService.get_department(conn, str(r["id"])) for r in rows]

    @staticmethod
    def delete_department(conn: sqlite3.Connection, dept_id: str, actor: User) -> bool:
        dept = OrganizationService.get_department(conn, dept_id)
        OrganizationService.assert_org_access(actor, dept["organization_id"])
        cur = conn.execute("DELETE FROM departments WHERE id = ?", (dept_id,))
        return cur.rowcount > 0

    @staticmethod
    def assign_user_to_department(conn: sqlite3.Connection, dept_id: str, user_id: str, actor: User) -> Dict[str, Any]:
        dept = OrganizationService.get_department(conn, dept_id)
        OrganizationService.assert_org_access(actor, dept["organization_id"])
        target_user = UserRepository.get_by_id(conn, user_id)
        if target_user is None or target_user.organization_id != dept["organization_id"]:
            raise MammoSenseAPIError(
                detail="User must exist within the same organization as the department.",
                status_code=403,
                error_code="TENANT_ISOLATION_VIOLATION",
            )
        now_iso = datetime.now(timezone.utc).isoformat()
        conn.execute(
            "INSERT OR IGNORE INTO department_members (department_id, user_id, assigned_at) VALUES (?, ?, ?)",
            (dept_id, user_id, now_iso),
        )
        conn.execute("UPDATE users SET department_id = ? WHERE id = ?", (dept_id, user_id))
        return OrganizationService.get_department(conn, dept_id)

    @staticmethod
    def list_users(conn: sqlite3.Connection, actor: User, organization_id: Optional[str] = None) -> List[Dict[str, Any]]:
        if actor.role.lower() == "super_admin" and not organization_id:
            rows = conn.execute(
                """
                SELECT u.*, d.name AS department_name
                FROM users u
                LEFT JOIN departments d ON d.id = u.department_id
                ORDER BY u.created_at DESC
                """
            ).fetchall()
        else:
            target_org = organization_id if (actor.role.lower() == "super_admin" and organization_id) else actor.organization_id
            rows = conn.execute(
                """
                SELECT u.*, d.name AS department_name
                FROM users u
                LEFT JOIN departments d ON d.id = u.department_id
                WHERE u.organization_id = ?
                ORDER BY u.created_at DESC
                """,
                (target_org,),
            ).fetchall()
        return [
            {
                "id": str(r["id"]),
                "name": str(r["name"]),
                "email": str(r["email"]),
                "role": str(r["role"]),
                "organization_id": str(r["organization_id"]),
                "department_id": str(r["department_id"]) if r["department_id"] else None,
                "department_name": str(r["department_name"]) if r["department_name"] else None,
                "status": str(r["status"]),
                "invited_by": str(r["invited_by"]) if r["invited_by"] else None,
                "created_at": str(r["created_at"]),
            }
            for r in rows
        ]

    @staticmethod
    def invite_user(
        conn: sqlite3.Connection,
        *,
        actor: User,
        name: str,
        email: str,
        password: str,
        role: str,
        organization_id: Optional[str] = None,
        department_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        settings = get_settings()
        role_clean = role.strip().lower()
        if role_clean not in settings.allowed_roles:
            raise PayloadValidationError(f"Unsupported role {role!r}.", status_code=422, error_code="INVALID_ROLE")
        if role_clean == "super_admin" and actor.role.lower() != "super_admin":
            raise MammoSenseAPIError("Only Super Admin can invite Super Admin accounts.", status_code=403, error_code="FORBIDDEN_ROLE")

        target_org = organization_id if (actor.role.lower() == "super_admin" and organization_id) else actor.organization_id
        OrganizationService.get_organization(conn, target_org)

        email_clean = email.strip().lower()
        if UserRepository.get_by_email(conn, email_clean) is not None:
            raise MammoSenseAPIError("User with this email already exists.", status_code=409, error_code="EMAIL_ALREADY_REGISTERED")

        if department_id:
            dept = OrganizationService.get_department(conn, department_id)
            if dept["organization_id"] != target_org:
                raise MammoSenseAPIError("Department belongs to a different organization.", status_code=403, error_code="TENANT_ISOLATION_VIOLATION")

        try:
            pw_hash = hash_password(password)
        except ValueError as exc:
            raise PayloadValidationError(str(exc), status_code=422, error_code="WEAK_PASSWORD") from exc

        user = UserRepository.create(
            conn,
            name=name,
            email=email_clean,
            hashed_password=pw_hash,
            role=role_clean,
            organization_id=target_org,
            department_id=department_id,
            invited_by=actor.id,
        )
        dept_name = None
        if user.department_id:
            dept_name = OrganizationService.get_department(conn, user.department_id)["name"]
        return {
            "id": user.id,
            "name": user.name,
            "email": user.email,
            "role": user.role,
            "organization_id": user.organization_id,
            "department_id": user.department_id,
            "department_name": dept_name,
            "status": user.status,
            "invited_by": user.invited_by,
            "created_at": user.created_at,
        }
