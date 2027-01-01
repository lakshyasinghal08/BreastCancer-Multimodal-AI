"""Relational entity models and parameterized repositories for MammoSense persistence."""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    return uuid.uuid4().hex


@dataclass(frozen=True)
class User:
    id: str
    name: str
    email: str
    hashed_password: str
    role: str
    created_at: str
    organization_id: str = "org-default"
    department_id: Optional[str] = None
    status: str = "active"
    invited_by: Optional[str] = None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "User":
        keys = row.keys()
        return cls(
            id=str(row["id"]),
            name=str(row["name"]),
            email=str(row["email"]),
            hashed_password=str(row["hashed_password"]),
            role=str(row["role"]),
            created_at=str(row["created_at"]),
            organization_id=str(row["organization_id"]) if "organization_id" in keys and row["organization_id"] else "org-default",
            department_id=str(row["department_id"]) if "department_id" in keys and row["department_id"] is not None else None,
            status=str(row["status"]) if "status" in keys and row["status"] else "active",
            invited_by=str(row["invited_by"]) if "invited_by" in keys and row["invited_by"] is not None else None,
        )


@dataclass(frozen=True)
class Patient:
    id: str
    patient_identifier: str
    created_by: str
    notes: Optional[str]
    created_at: str
    organization_id: str = "org-default"
    department_id: Optional[str] = None
    assigned_doctor_id: Optional[str] = None
    status: str = "active"

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "Patient":
        keys = row.keys()
        notes_val = row["notes"] if "notes" in keys else None
        return cls(
            id=str(row["id"]),
            patient_identifier=str(row["patient_identifier"]),
            created_by=str(row["created_by"]),
            notes=str(notes_val) if notes_val is not None else None,
            created_at=str(row["created_at"]),
            organization_id=str(row["organization_id"]) if "organization_id" in keys and row["organization_id"] else "org-default",
            department_id=str(row["department_id"]) if "department_id" in keys and row["department_id"] is not None else None,
            assigned_doctor_id=str(row["assigned_doctor_id"]) if "assigned_doctor_id" in keys and row["assigned_doctor_id"] is not None else None,
            status=str(row["status"]) if "status" in keys and row["status"] else "active",
        )


@dataclass(frozen=True)
class ClinicalCase:
    id: str
    patient_id: str
    created_by: str
    available_modalities: List[str]
    task_type: str
    status: str
    notes: Optional[str]
    created_at: str
    organization_id: str = "org-default"
    department_id: Optional[str] = None
    assigned_doctor_id: Optional[str] = None
    assigned_radiologist_id: Optional[str] = None
    workflow_stage: str = "NEW"
    reviewed_by: Optional[str] = None
    reviewed_at: Optional[str] = None
    approved_by: Optional[str] = None
    approved_at: Optional[str] = None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "ClinicalCase":
        keys = row.keys()
        mods = json.loads(str(row["available_modalities"] or "[]"))
        return cls(
            id=str(row["id"]),
            patient_id=str(row["patient_id"]),
            created_by=str(row["created_by"]),
            available_modalities=[str(m) for m in mods],
            task_type=str(row["task_type"]),
            status=str(row["status"]),
            notes=str(row["notes"]) if row["notes"] is not None else None,
            created_at=str(row["created_at"]),
            organization_id=str(row["organization_id"]) if "organization_id" in keys and row["organization_id"] else "org-default",
            department_id=str(row["department_id"]) if "department_id" in keys and row["department_id"] is not None else None,
            assigned_doctor_id=str(row["assigned_doctor_id"]) if "assigned_doctor_id" in keys and row["assigned_doctor_id"] is not None else None,
            assigned_radiologist_id=str(row["assigned_radiologist_id"]) if "assigned_radiologist_id" in keys and row["assigned_radiologist_id"] is not None else None,
            workflow_stage=str(row["workflow_stage"]) if "workflow_stage" in keys and row["workflow_stage"] else "NEW",
            reviewed_by=str(row["reviewed_by"]) if "reviewed_by" in keys and row["reviewed_by"] is not None else None,
            reviewed_at=str(row["reviewed_at"]) if "reviewed_at" in keys and row["reviewed_at"] is not None else None,
            approved_by=str(row["approved_by"]) if "approved_by" in keys and row["approved_by"] is not None else None,
            approved_at=str(row["approved_at"]) if "approved_at" in keys and row["approved_at"] is not None else None,
        )


@dataclass(frozen=True)
class DiagnosticReport:
    id: str
    case_id: str
    user_id: str
    modalities_used: List[str]
    missing_modalities: List[str]
    prediction: str
    predicted_label: int
    confidence: float
    uncertainty: float
    triage_tier: str
    agreement_pct: float
    model_version: str
    latency_ms: float
    result_summary: Optional[Dict[str, Any]]
    created_at: str
    organization_id: str = "org-default"

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "DiagnosticReport":
        keys = row.keys()
        mods = json.loads(str(row["modalities_used"] or "[]"))
        miss = json.loads(str(row["missing_modalities"] or "[]")) if "missing_modalities" in keys else []
        raw_summary = row["result_summary_json"] if "result_summary_json" in keys else None
        summary_dict = json.loads(str(raw_summary)) if raw_summary else None
        return cls(
            id=str(row["id"]),
            case_id=str(row["case_id"]),
            user_id=str(row["user_id"]),
            modalities_used=[str(m) for m in mods],
            missing_modalities=[str(m) for m in miss],
            prediction=str(row["prediction"]),
            predicted_label=int(row["predicted_label"]),
            confidence=float(row["confidence"]),
            uncertainty=float(row["uncertainty"]),
            triage_tier=str(row["triage_tier"]),
            agreement_pct=float(row["agreement_pct"]),
            model_version=str(row["model_version"]),
            latency_ms=float(row["latency_ms"]),
            result_summary=summary_dict,
            created_at=str(row["created_at"]),
            organization_id=str(row["organization_id"]) if "organization_id" in keys and row["organization_id"] else "org-default",
        )


class UserRepository:
    @staticmethod
    def create(
        conn: sqlite3.Connection,
        *,
        name: str,
        email: str,
        hashed_password: str,
        role: str,
        organization_id: str = "org-default",
        department_id: Optional[str] = None,
        status: str = "active",
        invited_by: Optional[str] = None,
    ) -> User:
        user = User(
            id=_new_id(),
            name=name.strip(),
            email=email.strip().lower(),
            hashed_password=hashed_password,
            role=role.strip().lower(),
            created_at=_utc_now_iso(),
            organization_id=organization_id.strip() or "org-default",
            department_id=department_id.strip() if department_id and department_id.strip() else None,
            status=status.strip().lower() or "active",
            invited_by=invited_by,
        )
        conn.execute(
            """
            INSERT INTO users (
                id, name, email, hashed_password, role,
                organization_id, department_id, status, invited_by, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user.id,
                user.name,
                user.email,
                user.hashed_password,
                user.role,
                user.organization_id,
                user.department_id,
                user.status,
                user.invited_by,
                user.created_at,
            ),
        )
        if user.department_id:
            conn.execute(
                "INSERT OR IGNORE INTO department_members (department_id, user_id, assigned_at) VALUES (?, ?, ?)",
                (user.department_id, user.id, user.created_at),
            )
        return user

    @staticmethod
    def get_by_email(conn: sqlite3.Connection, email: str) -> Optional[User]:
        row = conn.execute(
            "SELECT * FROM users WHERE email = ?",
            (email.strip().lower(),),
        ).fetchone()
        return User.from_row(row) if row is not None else None

    @staticmethod
    def get_by_id(conn: sqlite3.Connection, user_id: str) -> Optional[User]:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return User.from_row(row) if row is not None else None


class PatientRepository:
    @staticmethod
    def create(
        conn: sqlite3.Connection,
        *,
        patient_identifier: str,
        created_by: str,
        notes: Optional[str] = None,
        organization_id: str = "org-default",
        department_id: Optional[str] = None,
        assigned_doctor_id: Optional[str] = None,
    ) -> Patient:
        patient = Patient(
            id=_new_id(),
            patient_identifier=patient_identifier.strip(),
            created_by=created_by,
            notes=notes.strip() if notes and notes.strip() else None,
            created_at=_utc_now_iso(),
            organization_id=organization_id.strip() or "org-default",
            department_id=department_id.strip() if department_id and department_id.strip() else None,
            assigned_doctor_id=assigned_doctor_id.strip() if assigned_doctor_id and assigned_doctor_id.strip() else created_by,
            status="active",
        )
        conn.execute(
            """
            INSERT INTO patients (
                id, patient_identifier, created_by, organization_id,
                department_id, assigned_doctor_id, status, notes, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                patient.id,
                patient.patient_identifier,
                patient.created_by,
                patient.organization_id,
                patient.department_id,
                patient.assigned_doctor_id,
                patient.status,
                patient.notes,
                patient.created_at,
            ),
        )
        return patient

    @staticmethod
    def get_by_identifier(conn: sqlite3.Connection, *, patient_identifier: str, created_by: str) -> Optional[Patient]:
        row = conn.execute(
            "SELECT * FROM patients WHERE created_by = ? AND patient_identifier = ?",
            (created_by, patient_identifier.strip()),
        ).fetchone()
        return Patient.from_row(row) if row is not None else None

    @staticmethod
    def get_or_create(
        conn: sqlite3.Connection,
        *,
        patient_identifier: str,
        created_by: str,
        notes: Optional[str] = None,
        organization_id: str = "org-default",
        department_id: Optional[str] = None,
        assigned_doctor_id: Optional[str] = None,
    ) -> Patient:
        existing = PatientRepository.get_by_identifier(
            conn, patient_identifier=patient_identifier, created_by=created_by
        )
        if existing is not None:
            return existing
        return PatientRepository.create(
            conn,
            patient_identifier=patient_identifier,
            created_by=created_by,
            notes=notes,
            organization_id=organization_id,
            department_id=department_id,
            assigned_doctor_id=assigned_doctor_id,
        )

    @staticmethod
    def get_by_id(conn: sqlite3.Connection, patient_id: str) -> Optional[Patient]:
        row = conn.execute("SELECT * FROM patients WHERE id = ?", (patient_id,)).fetchone()
        return Patient.from_row(row) if row is not None else None

    @staticmethod
    def list_for_user(
        conn: sqlite3.Connection,
        *,
        user_id: str,
        include_all: bool = False,
        organization_id: Optional[str] = None,
        search: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query = """
            SELECT
                p.*,
                (SELECT COUNT(*) FROM clinical_cases c WHERE c.patient_id = p.id) AS case_count,
                (SELECT MAX(c.created_at) FROM clinical_cases c WHERE c.patient_id = p.id) AS latest_case_at
            FROM patients p
            WHERE 1=1
        """
        params: List[Any] = []
        if organization_id and organization_id.strip():
            query += " AND p.organization_id = ?"
            params.append(organization_id.strip())
        if not include_all:
            query += " AND (p.created_by = ? OR p.assigned_doctor_id = ?)"
            params.extend([user_id, user_id])
        if search and search.strip():
            query += " AND (LOWER(p.patient_identifier) LIKE ? OR LOWER(COALESCE(p.notes, '')) LIKE ?)"
            q_like = f"%{search.strip().lower()}%"
            params.extend([q_like, q_like])
        query += " ORDER BY p.created_at DESC"
        rows = conn.execute(query, tuple(params)).fetchall()
        return [
            {
                "patient": Patient.from_row(row),
                "case_count": int(row["case_count"] or 0),
                "latest_case_at": str(row["latest_case_at"]) if row["latest_case_at"] is not None else None,
            }
            for row in rows
        ]

    @staticmethod
    def delete(conn: sqlite3.Connection, patient_id: str) -> bool:
        cur = conn.execute("DELETE FROM patients WHERE id = ?", (patient_id,))
        return cur.rowcount > 0


class CaseRepository:
    @staticmethod
    def create(
        conn: sqlite3.Connection,
        *,
        patient_id: str,
        created_by: str,
        task_type: str,
        available_modalities: List[str],
        notes: Optional[str] = None,
        status: str = "created",
        organization_id: str = "org-default",
        department_id: Optional[str] = None,
        assigned_doctor_id: Optional[str] = None,
        assigned_radiologist_id: Optional[str] = None,
        workflow_stage: str = "NEW",
    ) -> ClinicalCase:
        eff_stage = "ASSIGNED" if (assigned_doctor_id or assigned_radiologist_id) else workflow_stage
        case = ClinicalCase(
            id=_new_id(),
            patient_id=patient_id,
            created_by=created_by,
            available_modalities=list(available_modalities),
            task_type=task_type,
            status=status,
            notes=notes.strip() if notes and notes.strip() else None,
            created_at=_utc_now_iso(),
            organization_id=organization_id.strip() or "org-default",
            department_id=department_id.strip() if department_id and department_id.strip() else None,
            assigned_doctor_id=assigned_doctor_id.strip() if assigned_doctor_id and assigned_doctor_id.strip() else None,
            assigned_radiologist_id=assigned_radiologist_id.strip() if assigned_radiologist_id and assigned_radiologist_id.strip() else None,
            workflow_stage=eff_stage,
        )
        conn.execute(
            """
            INSERT INTO clinical_cases (
                id, patient_id, created_by, organization_id, department_id,
                assigned_doctor_id, assigned_radiologist_id,
                available_modalities, task_type, status, workflow_stage, notes, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                case.id,
                case.patient_id,
                case.created_by,
                case.organization_id,
                case.department_id,
                case.assigned_doctor_id,
                case.assigned_radiologist_id,
                json.dumps(case.available_modalities),
                case.task_type,
                case.status,
                case.workflow_stage,
                case.notes,
                case.created_at,
            ),
        )
        return case

    @staticmethod
    def get_by_id(conn: sqlite3.Connection, case_id: str) -> Optional[Dict[str, Any]]:
        row = conn.execute(
            """
            SELECT c.*, p.patient_identifier
            FROM clinical_cases c
            JOIN patients p ON p.id = c.patient_id
            WHERE c.id = ?
            """,
            (case_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "case": ClinicalCase.from_row(row),
            "patient_identifier": str(row["patient_identifier"]),
        }

    @staticmethod
    def list_for_user(
        conn: sqlite3.Connection,
        *,
        user_id: str,
        include_all: bool = False,
        organization_id: Optional[str] = None,
        patient_id: Optional[str] = None,
        search: Optional[str] = None,
        status: Optional[str] = None,
        task_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query = """
            SELECT
                c.*,
                p.patient_identifier,
                (SELECT COUNT(*) FROM diagnostic_reports r WHERE r.case_id = c.id) AS report_count,
                (SELECT r.id FROM diagnostic_reports r WHERE r.case_id = c.id ORDER BY r.created_at DESC LIMIT 1) AS latest_report_id,
                (SELECT r.prediction FROM diagnostic_reports r WHERE r.case_id = c.id ORDER BY r.created_at DESC LIMIT 1) AS latest_prediction,
                (SELECT r.confidence FROM diagnostic_reports r WHERE r.case_id = c.id ORDER BY r.created_at DESC LIMIT 1) AS latest_confidence,
                (SELECT r.triage_tier FROM diagnostic_reports r WHERE r.case_id = c.id ORDER BY r.created_at DESC LIMIT 1) AS latest_triage_tier
            FROM clinical_cases c
            JOIN patients p ON p.id = c.patient_id
            WHERE 1=1
        """
        params: List[Any] = []
        if organization_id and organization_id.strip():
            query += " AND c.organization_id = ?"
            params.append(organization_id.strip())
        if not include_all:
            query += " AND (c.created_by = ? OR c.assigned_doctor_id = ? OR c.assigned_radiologist_id = ?)"
            params.extend([user_id, user_id, user_id])
        if patient_id and patient_id.strip():
            query += " AND c.patient_id = ?"
            params.append(patient_id.strip())
        if status and status.strip():
            query += " AND c.status = ?"
            params.append(status.strip().lower())
        if task_type and task_type.strip():
            query += " AND c.task_type = ?"
            params.append(task_type.strip().lower())
        if search and search.strip():
            query += " AND (LOWER(p.patient_identifier) LIKE ? OR LOWER(COALESCE(c.notes, '')) LIKE ? OR LOWER(c.id) LIKE ?)"
            q_like = f"%{search.strip().lower()}%"
            params.extend([q_like, q_like, q_like])
        query += " ORDER BY c.created_at DESC"
        rows = conn.execute(query, tuple(params)).fetchall()
        results: List[Dict[str, Any]] = []
        for row in rows:
            results.append(
                {
                    "case": ClinicalCase.from_row(row),
                    "patient_identifier": str(row["patient_identifier"]),
                    "report_count": int(row["report_count"] or 0),
                    "latest_report_id": str(row["latest_report_id"]) if row["latest_report_id"] is not None else None,
                    "latest_prediction": str(row["latest_prediction"]) if row["latest_prediction"] is not None else None,
                    "latest_confidence": float(row["latest_confidence"]) if row["latest_confidence"] is not None else None,
                    "latest_triage_tier": str(row["latest_triage_tier"]) if row["latest_triage_tier"] is not None else None,
                }
            )
        return results

    @staticmethod
    def update(
        conn: sqlite3.Connection,
        *,
        case_id: str,
        status: Optional[str] = None,
        task_type: Optional[str] = None,
        available_modalities: Optional[List[str]] = None,
        notes: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        updates: List[str] = []
        params: List[Any] = []
        if status is not None:
            updates.append("status = ?")
            params.append(status.strip().lower())
        if task_type is not None:
            updates.append("task_type = ?")
            params.append(task_type.strip().lower())
        if available_modalities is not None:
            updates.append("available_modalities = ?")
            params.append(json.dumps(available_modalities))
        if notes is not None:
            updates.append("notes = ?")
            params.append(notes.strip() if notes.strip() else None)
        if updates:
            params.append(case_id)
            conn.execute(f"UPDATE clinical_cases SET {', '.join(updates)} WHERE id = ?", tuple(params))
        return CaseRepository.get_by_id(conn, case_id)

    @staticmethod
    def mark_analyzed(
        conn: sqlite3.Connection,
        *,
        case_id: str,
        available_modalities: List[str],
    ) -> None:
        conn.execute(
            """
            UPDATE clinical_cases
            SET available_modalities = ?, status = 'analyzed', workflow_stage = 'AI_COMPLETED'
            WHERE id = ?
            """,
            (json.dumps(available_modalities), case_id),
        )

    @staticmethod
    def delete(conn: sqlite3.Connection, case_id: str) -> bool:
        cur = conn.execute("DELETE FROM clinical_cases WHERE id = ?", (case_id,))
        return cur.rowcount > 0


class ReportRepository:
    @staticmethod
    def create(
        conn: sqlite3.Connection,
        *,
        case_id: str,
        user_id: str,
        modalities_used: List[str],
        missing_modalities: List[str],
        prediction: str,
        predicted_label: int,
        confidence: float,
        uncertainty: float,
        triage_tier: str,
        agreement_pct: float,
        model_version: str,
        latency_ms: float,
        result_summary: Optional[Dict[str, Any]] = None,
        organization_id: Optional[str] = None,
    ) -> DiagnosticReport:
        eff_org = organization_id
        if not eff_org:
            c_row = conn.execute("SELECT organization_id FROM clinical_cases WHERE id = ?", (case_id,)).fetchone()
            eff_org = str(c_row["organization_id"]) if c_row and c_row["organization_id"] else "org-default"
        report = DiagnosticReport(
            id=_new_id(),
            case_id=case_id,
            user_id=user_id,
            modalities_used=list(modalities_used),
            missing_modalities=list(missing_modalities),
            prediction=prediction,
            predicted_label=int(predicted_label),
            confidence=float(confidence),
            uncertainty=float(uncertainty),
            triage_tier=triage_tier,
            agreement_pct=float(agreement_pct),
            model_version=model_version,
            latency_ms=float(latency_ms),
            result_summary=result_summary,
            created_at=_utc_now_iso(),
            organization_id=eff_org,
        )
        conn.execute(
            """
            INSERT INTO diagnostic_reports (
                id, case_id, user_id, organization_id, modalities_used, missing_modalities, prediction, predicted_label,
                confidence, uncertainty, triage_tier, agreement_pct, model_version, latency_ms,
                result_summary_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                report.id,
                report.case_id,
                report.user_id,
                report.organization_id,
                json.dumps(report.modalities_used),
                json.dumps(report.missing_modalities),
                report.prediction,
                report.predicted_label,
                report.confidence,
                report.uncertainty,
                report.triage_tier,
                report.agreement_pct,
                report.model_version,
                report.latency_ms,
                json.dumps(report.result_summary) if report.result_summary is not None else None,
                report.created_at,
            ),
        )
        return report

    @staticmethod
    def get_by_id(conn: sqlite3.Connection, report_id: str) -> Optional[Dict[str, Any]]:
        row = conn.execute(
            """
            SELECT r.*, c.task_type, c.status AS case_status, c.assigned_doctor_id, c.assigned_radiologist_id,
                   p.id AS patient_id, p.patient_identifier
            FROM diagnostic_reports r
            JOIN clinical_cases c ON c.id = r.case_id
            JOIN patients p ON p.id = c.patient_id
            WHERE r.id = ?
            """,
            (report_id,),
        ).fetchone()
        if row is None:
            return None
        return {
            "report": DiagnosticReport.from_row(row),
            "task_type": str(row["task_type"]),
            "case_status": str(row["case_status"]),
            "patient_id": str(row["patient_id"]),
            "patient_identifier": str(row["patient_identifier"]),
            "assigned_doctor_id": str(row["assigned_doctor_id"]) if row["assigned_doctor_id"] else None,
            "assigned_radiologist_id": str(row["assigned_radiologist_id"]) if row["assigned_radiologist_id"] else None,
        }

    @staticmethod
    def list_for_case(conn: sqlite3.Connection, case_id: str) -> List[DiagnosticReport]:
        rows = conn.execute(
            "SELECT * FROM diagnostic_reports WHERE case_id = ? ORDER BY created_at DESC",
            (case_id,),
        ).fetchall()
        return [DiagnosticReport.from_row(r) for r in rows]

    @staticmethod
    def list_for_user(
        conn: sqlite3.Connection,
        *,
        user_id: str,
        include_all: bool = False,
        organization_id: Optional[str] = None,
        search: Optional[str] = None,
        task_type: Optional[str] = None,
        triage_tier: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query = """
            SELECT r.*, c.task_type, c.status AS case_status, p.id AS patient_id, p.patient_identifier
            FROM diagnostic_reports r
            JOIN clinical_cases c ON c.id = r.case_id
            JOIN patients p ON p.id = c.patient_id
            WHERE 1=1
        """
        params: List[Any] = []
        if organization_id and organization_id.strip():
            query += " AND r.organization_id = ?"
            params.append(organization_id.strip())
        if not include_all:
            query += " AND (r.user_id = ? OR c.assigned_doctor_id = ? OR c.assigned_radiologist_id = ?)"
            params.extend([user_id, user_id, user_id])
        if task_type and task_type.strip():
            query += " AND c.task_type = ?"
            params.append(task_type.strip().lower())
        if triage_tier and triage_tier.strip():
            query += " AND LOWER(r.triage_tier) LIKE ?"
            params.append(f"%{triage_tier.strip().lower()}%")
        if search and search.strip():
            query += " AND (LOWER(p.patient_identifier) LIKE ? OR LOWER(r.prediction) LIKE ? OR LOWER(r.model_version) LIKE ?)"
            q_like = f"%{search.strip().lower()}%"
            params.extend([q_like, q_like, q_like])
        query += " ORDER BY r.created_at DESC"
        rows = conn.execute(query, tuple(params)).fetchall()
        return [
            {
                "report": DiagnosticReport.from_row(row),
                "task_type": str(row["task_type"]),
                "case_status": str(row["case_status"]),
                "patient_id": str(row["patient_id"]),
                "patient_identifier": str(row["patient_identifier"]),
            }
            for row in rows
        ]


class RevokedTokenRepository:
    """Persistent repository for invalidated JWT token identifiers (`jti`)."""

    @staticmethod
    def revoke(conn: sqlite3.Connection, jti: str, expires_at: str) -> None:
        now_iso = _utc_now_iso()
        conn.execute("DELETE FROM revoked_tokens WHERE expires_at < ?", (now_iso,))
        conn.execute(
            "INSERT OR IGNORE INTO revoked_tokens (jti, expires_at) VALUES (?, ?)",
            (jti, expires_at),
        )

    @staticmethod
    def is_revoked(conn: sqlite3.Connection, jti: str) -> bool:
        if not jti:
            return False
        row = conn.execute(
            "SELECT 1 FROM revoked_tokens WHERE jti = ?",
            (jti,),
        ).fetchone()
        return row is not None
