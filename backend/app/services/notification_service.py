"""In-App Clinical Collaboration & Workflow Notification Service."""

from __future__ import annotations

import sqlite3
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


class NotificationService:
    """Manages user-scoped notifications inside a hospital organization."""

    @staticmethod
    def create(
        conn: sqlite3.Connection,
        *,
        user_id: str,
        organization_id: str,
        title: str,
        message: str,
        resource_type: Optional[str] = None,
        resource_id: Optional[str] = None,
    ) -> str:
        nid = uuid.uuid4().hex
        now_iso = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """
            INSERT INTO notifications (id, user_id, organization_id, title, message, resource_type, resource_id, is_read, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (nid, user_id, organization_id, title, message, resource_type, resource_id, now_iso),
        )
        return nid

    @staticmethod
    def list_for_user(conn: sqlite3.Connection, user_id: str, limit: int = 30) -> List[Dict[str, Any]]:
        rows = conn.execute(
            "SELECT * FROM notifications WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
            (user_id, max(1, min(int(limit), 100))),
        ).fetchall()
        return [
            {
                "id": str(r["id"]),
                "user_id": str(r["user_id"]),
                "organization_id": str(r["organization_id"]),
                "title": str(r["title"]),
                "message": str(r["message"]),
                "resource_type": str(r["resource_type"]) if r["resource_type"] else None,
                "resource_id": str(r["resource_id"]) if r["resource_id"] else None,
                "is_read": bool(r["is_read"]),
                "created_at": str(r["created_at"]),
            }
            for r in rows
        ]

    @staticmethod
    def mark_read(conn: sqlite3.Connection, notification_id: str, user_id: str) -> bool:
        cur = conn.execute(
            "UPDATE notifications SET is_read = 1 WHERE id = ? AND user_id = ?",
            (notification_id, user_id),
        )
        return cur.rowcount > 0
