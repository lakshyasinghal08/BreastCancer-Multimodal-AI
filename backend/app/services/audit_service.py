"""Enterprise Healthcare Audit Trail Service."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


class AuditService:
    """Records immutable organization-scoped audit events for sensitive clinical actions."""

    @staticmethod
    def record_event(
        conn: sqlite3.Connection,
        *,
        organization_id: str,
        user_id: Optional[str],
        user_email: Optional[str],
        user_role: Optional[str],
        action: str,
        resource_type: str,
        resource_id: Optional[str] = None,
        ip_address: str = "unknown",
        status: str = "success",
        detail: Optional[Dict[str, Any]] = None,
    ) -> str:
        log_id = uuid.uuid4().hex
        now_iso = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """
            INSERT INTO enterprise_audit_logs (
                id, organization_id, user_id, user_email, user_role,
                action, resource_type, resource_id, ip_address, status, detail_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                log_id,
                organization_id or "org-default",
                user_id,
                user_email,
                user_role,
                action.strip().upper(),
                resource_type.strip().lower(),
                resource_id,
                ip_address or "unknown",
                status.strip().lower(),
                json.dumps(detail) if detail is not None else None,
                now_iso,
            ),
        )
        return log_id

    @staticmethod
    def query_logs(
        conn: sqlite3.Connection,
        *,
        organization_id: Optional[str],
        include_all_orgs: bool = False,
        action: Optional[str] = None,
        search: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        query = "SELECT * FROM enterprise_audit_logs WHERE 1=1"
        params: List[Any] = []
        if not include_all_orgs:
            query += " AND organization_id = ?"
            params.append(organization_id or "org-default")
        elif organization_id and organization_id.strip():
            query += " AND organization_id = ?"
            params.append(organization_id.strip())
        if action and action.strip():
            query += " AND UPPER(action) = ?"
            params.append(action.strip().upper())
        if search and search.strip():
            q = f"%{search.strip().lower()}%"
            query += " AND (LOWER(action) LIKE ? OR LOWER(COALESCE(user_email,'')) LIKE ? OR LOWER(resource_type) LIKE ? OR LOWER(COALESCE(resource_id,'')) LIKE ?)"
            params.extend([q, q, q, q])
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(max(1, min(int(limit), 500)))
        rows = conn.execute(query, tuple(params)).fetchall()
        out: List[Dict[str, Any]] = []
        for r in rows:
            detail_raw = r["detail_json"]
            out.append(
                {
                    "id": str(r["id"]),
                    "organization_id": str(r["organization_id"]),
                    "user_id": str(r["user_id"]) if r["user_id"] else None,
                    "user_email": str(r["user_email"]) if r["user_email"] else None,
                    "user_role": str(r["user_role"]) if r["user_role"] else None,
                    "action": str(r["action"]),
                    "resource_type": str(r["resource_type"]),
                    "resource_id": str(r["resource_id"]) if r["resource_id"] else None,
                    "ip_address": str(r["ip_address"]),
                    "status": str(r["status"]),
                    "detail": json.loads(str(detail_raw)) if detail_raw else None,
                    "created_at": str(r["created_at"]),
                }
            )
        return out
