"""Clinical Case Assignment, Lifecycle Review, Notes, Collaboration & Timeline Service."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from ..core.exceptions import MammoSenseAPIError, PayloadValidationError, ResourceNotFoundError
from ..database.models import CaseRepository, User, UserRepository
from .audit_service import AuditService
from .notification_service import NotificationService
from .organization_service import OrganizationService
from .permission_service import PermissionService


class WorkflowService:
    """Orchestrates hospital-grade case lifecycle, assignments, notes, comments, and timelines."""

    @staticmethod
    def record_timeline_event(
        conn: sqlite3.Connection,
        *,
        case_id: str,
        organization_id: str,
        actor_id: Optional[str],
        event_type: str,
        title: str,
        description: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> str:
        ev_id = uuid.uuid4().hex
        now_iso = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """
            INSERT INTO case_timeline_events (
                id, case_id, organization_id, actor_id, event_type, title, description, metadata_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ev_id,
                case_id,
                organization_id or "org-default",
                actor_id,
                event_type.strip().upper(),
                title.strip(),
                description.strip(),
                json.dumps(metadata) if metadata is not None else None,
                now_iso,
            ),
        )
        return ev_id

    @staticmethod
    def _load_authorized_case(conn: sqlite3.Connection, case_id: str, actor: User) -> Dict[str, Any]:
        found = CaseRepository.get_by_id(conn, case_id)
        if found is None:
            raise ResourceNotFoundError(f"Clinical case {case_id!r} not found.", error_code="CASE_NOT_FOUND")
        c = found["case"]
        OrganizationService.assert_org_access(actor, c.organization_id)
        return found

    @staticmethod
    def assign_case(
        conn: sqlite3.Connection,
        *,
        case_id: str,
        actor: User,
        assigned_to_user_id: str,
        department_id: Optional[str],
        role_focus: str,
        notes: Optional[str],
        ip_address: str = "unknown",
    ) -> Dict[str, Any]:
        PermissionService.require_permission(conn, actor.role, "ASSIGN_CASE")
        found = WorkflowService._load_authorized_case(conn, case_id, actor)
        c = found["case"]

        assignee = UserRepository.get_by_id(conn, assigned_to_user_id)
        if assignee is None:
            raise ResourceNotFoundError(f"Assignee user {assigned_to_user_id!r} not found.", error_code="USER_NOT_FOUND")
        OrganizationService.assert_org_access(actor, assignee.organization_id)
        if assignee.organization_id != c.organization_id:
            raise MammoSenseAPIError("Assignee must belong to the same organization.", status_code=403, error_code="TENANT_ISOLATION_VIOLATION")

        eff_dept = department_id or c.department_id or assignee.department_id
        if eff_dept:
            dept_info = OrganizationService.get_department(conn, eff_dept)
            if dept_info["organization_id"] != c.organization_id:
                raise MammoSenseAPIError("Department belongs to a different organization.", status_code=403, error_code="TENANT_ISOLATION_VIOLATION")

        now_iso = datetime.now(timezone.utc).isoformat()
        assign_id = uuid.uuid4().hex
        conn.execute(
            """
            INSERT INTO case_assignments (
                id, case_id, organization_id, department_id, assigned_to_user_id,
                assigned_by_user_id, role_focus, status, notes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)
            """,
            (assign_id, case_id, c.organization_id, eff_dept, assignee.id, actor.id, role_focus, notes, now_iso),
        )

        col = "assigned_radiologist_id" if role_focus == "radiologist" else "assigned_doctor_id"
        new_status = "assigned" if c.status in {"created", "new"} else c.status
        new_stage = "ASSIGNED" if c.workflow_stage in {"NEW", "ASSIGNED"} else c.workflow_stage
        conn.execute(
            f"UPDATE clinical_cases SET {col} = ?, department_id = COALESCE(?, department_id), status = ?, workflow_stage = ? WHERE id = ?",
            (assignee.id, eff_dept, new_status, new_stage, case_id),
        )

        WorkflowService.record_timeline_event(
            conn,
            case_id=case_id,
            organization_id=c.organization_id,
            actor_id=actor.id,
            event_type="CASE_ASSIGNED",
            title=f"Assigned to {assignee.name} ({role_focus})",
            description=notes or f"{actor.name} assigned case to {assignee.name} ({assignee.role}).",
            metadata={"assigned_to": assignee.id, "role_focus": role_focus, "department_id": eff_dept},
        )
        NotificationService.create(
            conn,
            user_id=assignee.id,
            organization_id=c.organization_id,
            title="New Clinical Case Assignment",
            message=f"{actor.name} assigned case {found['patient_identifier']} to you ({role_focus}).",
            resource_type="case",
            resource_id=case_id,
        )
        AuditService.record_event(
            conn,
            organization_id=c.organization_id,
            user_id=actor.id,
            user_email=actor.email,
            user_role=actor.role,
            action="CASE_ASSIGNED",
            resource_type="case",
            resource_id=case_id,
            ip_address=ip_address,
            detail={"assigned_to": assignee.id, "role_focus": role_focus},
        )
        return {"assignment_id": assign_id, "case_id": case_id, "assigned_to": assignee.name, "role_focus": role_focus, "workflow_stage": new_stage}

    @staticmethod
    def review_case(
        conn: sqlite3.Connection,
        *,
        case_id: str,
        actor: User,
        decision: str,
        review_notes: str,
        ip_address: str = "unknown",
    ) -> Dict[str, Any]:
        req_perm = "APPROVE_CASE" if decision == "approved" else "REVIEW_CASE"
        PermissionService.require_permission(conn, actor.role, req_perm)
        found = WorkflowService._load_authorized_case(conn, case_id, actor)
        c = found["case"]
        now_iso = datetime.now(timezone.utc).isoformat()

        stage_map = {
            "under_review": ("under_review", "UNDER_REVIEW"),
            "approved": ("approved", "APPROVED"),
            "revision_requested": ("under_review", "UNDER_REVIEW"),
            "archived": ("archived", "ARCHIVED"),
        }
        if decision not in stage_map:
            raise PayloadValidationError(f"Unsupported review decision: {decision!r}", status_code=422)
        new_status, new_stage = stage_map[decision]

        if decision == "approved":
            conn.execute(
                """
                UPDATE clinical_cases
                SET status = ?, workflow_stage = ?, reviewed_by = COALESCE(reviewed_by, ?),
                    reviewed_at = COALESCE(reviewed_at, ?), approved_by = ?, approved_at = ?
                WHERE id = ?
                """,
                (new_status, new_stage, actor.id, now_iso, actor.id, now_iso, case_id),
            )
        else:
            conn.execute(
                """
                UPDATE clinical_cases
                SET status = ?, workflow_stage = ?, reviewed_by = ?, reviewed_at = ?
                WHERE id = ?
                """,
                (new_status, new_stage, actor.id, now_iso, case_id),
            )

        # Also persist structured review clinical note automatically
        WorkflowService.add_note(
            conn,
            case_id=case_id,
            actor=actor,
            note_type="review",
            content=f"[{decision.upper()}] {review_notes.strip()}",
            visibility="organization",
            ip_address=ip_address,
            emit_timeline=False,
        )
        WorkflowService.record_timeline_event(
            conn,
            case_id=case_id,
            organization_id=c.organization_id,
            actor_id=actor.id,
            event_type="CASE_REVIEWED" if decision != "approved" else "CASE_APPROVED",
            title=f"{actor.role.replace('_', ' ').title()} Review: {decision.replace('_', ' ').title()}",
            description=review_notes.strip(),
            metadata={"decision": decision, "workflow_stage": new_stage},
        )
        if c.created_by != actor.id:
            NotificationService.create(
                conn,
                user_id=c.created_by,
                organization_id=c.organization_id,
                title=f"Case {new_stage.replace('_', ' ').title()}",
                message=f"{actor.name} ({actor.role}) submitted review '{decision}' on {found['patient_identifier']}.",
                resource_type="case",
                resource_id=case_id,
            )
        AuditService.record_event(
            conn,
            organization_id=c.organization_id,
            user_id=actor.id,
            user_email=actor.email,
            user_role=actor.role,
            action="CASE_REVIEW" if decision != "approved" else "CASE_APPROVED",
            resource_type="case",
            resource_id=case_id,
            ip_address=ip_address,
            detail={"decision": decision, "workflow_stage": new_stage},
        )
        return {"case_id": case_id, "status": new_status, "workflow_stage": new_stage, "reviewed_by": actor.name}

    @staticmethod
    def add_note(
        conn: sqlite3.Connection,
        *,
        case_id: str,
        actor: User,
        note_type: str,
        content: str,
        visibility: str = "organization",
        ip_address: str = "unknown",
        emit_timeline: bool = True,
    ) -> Dict[str, Any]:
        PermissionService.require_permission(conn, actor.role, "ADD_NOTES")
        found = WorkflowService._load_authorized_case(conn, case_id, actor)
        c = found["case"]

        ver_row = conn.execute(
            "SELECT COALESCE(MAX(version), 0) FROM clinical_notes WHERE case_id = ? AND note_type = ?",
            (case_id, note_type.strip().lower()),
        ).fetchone()
        next_ver = int(ver_row[0]) + 1 if ver_row else 1
        note_id = uuid.uuid4().hex
        now_iso = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """
            INSERT INTO clinical_notes (
                id, case_id, organization_id, author_id, note_type, content, visibility, version, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (note_id, case_id, c.organization_id, actor.id, note_type.strip().lower(), content.strip(), visibility.strip().lower(), next_ver, now_iso, now_iso),
        )
        if emit_timeline:
            WorkflowService.record_timeline_event(
                conn,
                case_id=case_id,
                organization_id=c.organization_id,
                actor_id=actor.id,
                event_type="NOTE_ADDED",
                title=f"{note_type.title()} Note Added (v{next_ver})",
                description=content.strip()[:160],
                metadata={"note_id": note_id, "note_type": note_type, "visibility": visibility},
            )
        AuditService.record_event(
            conn,
            organization_id=c.organization_id,
            user_id=actor.id,
            user_email=actor.email,
            user_role=actor.role,
            action="CLINICAL_NOTE_ADDED",
            resource_type="clinical_note",
            resource_id=note_id,
            ip_address=ip_address,
            detail={"case_id": case_id, "note_type": note_type, "version": next_ver},
        )
        return {
            "id": note_id,
            "case_id": case_id,
            "organization_id": c.organization_id,
            "author_id": actor.id,
            "author_name": actor.name,
            "author_role": actor.role,
            "note_type": note_type.strip().lower(),
            "content": content.strip(),
            "visibility": visibility.strip().lower(),
            "version": next_ver,
            "created_at": now_iso,
            "updated_at": now_iso,
        }

    @staticmethod
    def list_notes(conn: sqlite3.Connection, *, case_id: str, actor: User) -> List[Dict[str, Any]]:
        found = WorkflowService._load_authorized_case(conn, case_id, actor)
        c = found["case"]
        rows = conn.execute(
            """
            SELECT n.*, u.name AS author_name, u.role AS author_role, u.department_id AS author_dept
            FROM clinical_notes n
            JOIN users u ON u.id = n.author_id
            WHERE n.case_id = ? AND n.organization_id = ?
            ORDER BY n.created_at DESC
            """,
            (case_id, c.organization_id),
        ).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            vis = str(r["visibility"])
            if vis == "private" and str(r["author_id"]) != actor.id:
                continue
            if vis == "department" and actor.role.lower() not in {"super_admin", "org_admin", "admin"}:
                if actor.department_id and c.department_id and actor.department_id != c.department_id and str(r["author_id"]) != actor.id:
                    continue
            out.append(
                {
                    "id": str(r["id"]),
                    "case_id": str(r["case_id"]),
                    "organization_id": str(r["organization_id"]),
                    "author_id": str(r["author_id"]),
                    "author_name": str(r["author_name"]),
                    "author_role": str(r["author_role"]),
                    "note_type": str(r["note_type"]),
                    "content": str(r["content"]),
                    "visibility": vis,
                    "version": int(r["version"]),
                    "created_at": str(r["created_at"]),
                    "updated_at": str(r["updated_at"]),
                }
            )
        return out

    @staticmethod
    def add_comment(
        conn: sqlite3.Connection,
        *,
        case_id: str,
        actor: User,
        content: str,
        parent_comment_id: Optional[str] = None,
        mentions: Optional[List[str]] = None,
        is_internal: bool = True,
        ip_address: str = "unknown",
    ) -> Dict[str, Any]:
        PermissionService.require_permission(conn, actor.role, "ADD_COMMENTS")
        found = WorkflowService._load_authorized_case(conn, case_id, actor)
        c = found["case"]
        cid = uuid.uuid4().hex
        now_iso = datetime.now(timezone.utc).isoformat()
        mentions_clean = [m.strip() for m in (mentions or []) if m.strip()]
        conn.execute(
            """
            INSERT INTO case_comments (
                id, case_id, organization_id, author_id, parent_comment_id, content, mentions_json, is_internal, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (cid, case_id, c.organization_id, actor.id, parent_comment_id, content.strip(), json.dumps(mentions_clean), 1 if is_internal else 0, now_iso),
        )
        WorkflowService.record_timeline_event(
            conn,
            case_id=case_id,
            organization_id=c.organization_id,
            actor_id=actor.id,
            event_type="COMMENT_POSTED",
            title=f"Comment by {actor.name}",
            description=content.strip()[:160],
            metadata={"comment_id": cid, "mentions": mentions_clean},
        )
        # Notify mentioned clinicians within the SAME organization only
        for m_ident in mentions_clean:
            u_row = conn.execute(
                "SELECT id FROM users WHERE organization_id = ? AND (id = ? OR LOWER(email) = ? OR LOWER(name) = ?)",
                (c.organization_id, m_ident, m_ident.lower(), m_ident.lower()),
            ).fetchone()
            if u_row and str(u_row["id"]) != actor.id:
                NotificationService.create(
                    conn,
                    user_id=str(u_row["id"]),
                    organization_id=c.organization_id,
                    title="Mentioned in Clinical Thread",
                    message=f"{actor.name} mentioned you on case {found['patient_identifier']}: {content.strip()[:90]}",
                    resource_type="case",
                    resource_id=case_id,
                )
        AuditService.record_event(
            conn,
            organization_id=c.organization_id,
            user_id=actor.id,
            user_email=actor.email,
            user_role=actor.role,
            action="CASE_COMMENT_ADDED",
            resource_type="case_comment",
            resource_id=cid,
            ip_address=ip_address,
            detail={"case_id": case_id},
        )
        return {
            "id": cid,
            "case_id": case_id,
            "organization_id": c.organization_id,
            "author_id": actor.id,
            "author_name": actor.name,
            "author_role": actor.role,
            "parent_comment_id": parent_comment_id,
            "content": content.strip(),
            "mentions": mentions_clean,
            "is_internal": is_internal,
            "created_at": now_iso,
        }

    @staticmethod
    def list_comments(conn: sqlite3.Connection, *, case_id: str, actor: User) -> List[Dict[str, Any]]:
        found = WorkflowService._load_authorized_case(conn, case_id, actor)
        c = found["case"]
        rows = conn.execute(
            """
            SELECT cm.*, u.name AS author_name, u.role AS author_role
            FROM case_comments cm
            JOIN users u ON u.id = cm.author_id
            WHERE cm.case_id = ? AND cm.organization_id = ?
            ORDER BY cm.created_at ASC
            """,
            (case_id, c.organization_id),
        ).fetchall()
        return [
            {
                "id": str(r["id"]),
                "case_id": str(r["case_id"]),
                "organization_id": str(r["organization_id"]),
                "author_id": str(r["author_id"]),
                "author_name": str(r["author_name"]),
                "author_role": str(r["author_role"]),
                "parent_comment_id": str(r["parent_comment_id"]) if r["parent_comment_id"] else None,
                "content": str(r["content"]),
                "mentions": json.loads(str(r["mentions_json"] or "[]")),
                "is_internal": bool(r["is_internal"]),
                "created_at": str(r["created_at"]),
            }
            for r in rows
        ]

    @staticmethod
    def get_case_timeline(conn: sqlite3.Connection, *, case_id: str, actor: User) -> List[Dict[str, Any]]:
        found = WorkflowService._load_authorized_case(conn, case_id, actor)
        c = found["case"]
        rows = conn.execute(
            """
            SELECT ev.*, u.name AS actor_name
            FROM case_timeline_events ev
            LEFT JOIN users u ON u.id = ev.actor_id
            WHERE ev.case_id = ? AND ev.organization_id = ?
            ORDER BY ev.created_at ASC
            """,
            (case_id, c.organization_id),
        ).fetchall()
        events = [
            {
                "id": str(r["id"]),
                "case_id": str(r["case_id"]),
                "organization_id": str(r["organization_id"]),
                "actor_id": str(r["actor_id"]) if r["actor_id"] else None,
                "actor_name": str(r["actor_name"]) if r["actor_name"] else None,
                "event_type": str(r["event_type"]),
                "title": str(r["title"]),
                "description": str(r["description"]),
                "metadata": json.loads(str(r["metadata_json"])) if r["metadata_json"] else None,
                "created_at": str(r["created_at"]),
            }
            for r in rows
        ]
        if not events:
            # Synthesize baseline creation event from persisted case timestamp
            events.append(
                {
                    "id": f"init-{c.id}",
                    "case_id": c.id,
                    "organization_id": c.organization_id,
                    "actor_id": c.created_by,
                    "actor_name": None,
                    "event_type": "CASE_CREATED",
                    "title": f"Case Created ({c.task_type})",
                    "description": f"Clinical case opened for {found['patient_identifier']}.",
                    "metadata": {"status": c.status},
                    "created_at": c.created_at,
                }
            )
        return events

    @staticmethod
    def get_enterprise_workspace(conn: sqlite3.Connection, actor: User) -> Dict[str, Any]:
        org = OrganizationService.get_organization(conn, actor.organization_id)
        dept_name = None
        if actor.department_id:
            try:
                dept_name = OrganizationService.get_department(conn, actor.department_id)["name"]
            except ResourceNotFoundError:
                dept_name = None
        perms = PermissionService.get_role_permissions(conn, actor.role)
        include_all_in_org = actor.role.lower() in {"super_admin", "org_admin", "admin"}
        case_rows = CaseRepository.list_for_user(
            conn,
            user_id=actor.id,
            include_all=include_all_in_org,
            organization_id=None if actor.role.lower() == "super_admin" else actor.organization_id,
        )
        assigned_cases = [
            {
                "id": item["case"].id,
                "patient_identifier": item["patient_identifier"],
                "task_type": item["case"].task_type,
                "status": item["case"].status,
                "workflow_stage": item["case"].workflow_stage,
                "latest_prediction": item["latest_prediction"],
                "latest_confidence": item["latest_confidence"],
                "latest_triage_tier": item["latest_triage_tier"],
                "latest_report_id": item["latest_report_id"],
                "created_at": item["case"].created_at,
            }
            for item in case_rows[:20]
        ]
        pending_reviews = [
            c for c in assigned_cases if c["workflow_stage"] in {"ASSIGNED", "AI_COMPLETED", "UNDER_REVIEW"}
        ]
        high_risk_count = sum(
            1
            for c in assigned_cases
            if (c.get("latest_prediction") and "malign" in str(c["latest_prediction"]).lower())
            or (c.get("latest_triage_tier") and "Tier 3" in str(c["latest_triage_tier"]))
        )
        today_prefix = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        today_count = sum(1 for item in case_rows if item["case"].created_at.startswith(today_prefix))

        act_rows = conn.execute(
            """
            SELECT ev.*, u.name AS actor_name
            FROM case_timeline_events ev
            LEFT JOIN users u ON u.id = ev.actor_id
            WHERE ev.organization_id = ?
            ORDER BY ev.created_at DESC
            LIMIT 15
            """,
            (actor.organization_id,),
        ).fetchall()
        recent_activity = [
            {
                "id": str(r["id"]),
                "case_id": str(r["case_id"]),
                "organization_id": str(r["organization_id"]),
                "actor_id": str(r["actor_id"]) if r["actor_id"] else None,
                "actor_name": str(r["actor_name"]) if r["actor_name"] else None,
                "event_type": str(r["event_type"]),
                "title": str(r["title"]),
                "description": str(r["description"]),
                "metadata": json.loads(str(r["metadata_json"])) if r["metadata_json"] else None,
                "created_at": str(r["created_at"]),
            }
            for r in act_rows
        ]
        notifications = NotificationService.list_for_user(conn, actor.id, limit=20)
        unread_cnt = sum(1 for n in notifications if not n["is_read"])

        rep_rows = conn.execute(
            """
            SELECT r.id, r.case_id, p.patient_identifier, r.prediction, r.confidence, r.triage_tier, r.created_at
            FROM diagnostic_reports r
            JOIN clinical_cases c ON c.id = r.case_id
            JOIN patients p ON p.id = c.patient_id
            WHERE r.organization_id = ?
            ORDER BY r.created_at DESC
            LIMIT 10
            """,
            (actor.organization_id,),
        ).fetchall()
        recent_reports = [dict(r) for r in rep_rows]

        return {
            "user_role": actor.role,
            "organization_id": actor.organization_id,
            "organization_name": org["name"],
            "department_id": actor.department_id,
            "department_name": dept_name,
            "permissions": perms,
            "today_cases_count": today_count,
            "high_risk_cases_count": high_risk_count,
            "pending_reviews_count": len(pending_reviews),
            "unread_notifications_count": unread_cnt,
            "assigned_cases": assigned_cases,
            "pending_reviews": pending_reviews,
            "recent_activity": recent_activity,
            "notifications": notifications,
            "recent_reports": recent_reports,
        }
