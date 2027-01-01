"""Granular Healthcare RBAC Permission Matrix Service."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Dict, List, Set

from ..core.exceptions import MammoSenseAPIError

ALL_PERMISSIONS: tuple[str, ...] = (
    "VIEW_PATIENT",
    "CREATE_PATIENT",
    "CREATE_CASE",
    "ASSIGN_CASE",
    "RUN_PREDICTION",
    "REVIEW_CASE",
    "APPROVE_CASE",
    "ADD_NOTES",
    "ADD_COMMENTS",
    "DOWNLOAD_REPORT",
    "VIEW_RESEARCH",
    "VIEW_DEMO",
    "MANAGE_DEPARTMENTS",
    "MANAGE_USERS",
    "MANAGE_PERMISSIONS",
    "VIEW_AUDIT_LOGS",
    "MANAGE_ORGANIZATIONS",
)

ROLE_DESCRIPTIONS: Dict[str, str] = {
    "super_admin": "Platform-wide healthcare administrator with cross-organization governance access.",
    "org_admin": "Hospital/institution administrator managing departments, users, permissions, and org audit logs.",
    "admin": "Organization workspace administrator (equivalent privileges to org_admin scoped to organization).",
    "doctor": "Attending physician/oncologist viewing assigned patients, running AI inference, adding notes, reviewing cases, and downloading reports.",
    "radiologist": "Imaging specialist reviewing radiology modalities, cases, notes, and confirming imaging findings.",
    "researcher": "Clinical researcher accessing anonymized research dashboards, validation cohorts, and research notes.",
    "nurse": "Care coordinator / nurse assistant creating intake records and adding non-diagnostic clinical notes.",
    "demo_user": "Read-only authenticated evaluator accessing public demo presets and research metrics.",
    "guest": "Public unauthenticated visitor restricted to sample evaluation mode.",
}

DEFAULT_ROLE_PERMISSIONS: Dict[str, List[str]] = {
    "super_admin": list(ALL_PERMISSIONS),
    "org_admin": [p for p in ALL_PERMISSIONS if p != "MANAGE_ORGANIZATIONS"],
    "admin": [p for p in ALL_PERMISSIONS if p != "MANAGE_ORGANIZATIONS"],
    "doctor": [
        "VIEW_PATIENT",
        "CREATE_PATIENT",
        "CREATE_CASE",
        "ASSIGN_CASE",
        "RUN_PREDICTION",
        "REVIEW_CASE",
        "APPROVE_CASE",
        "ADD_NOTES",
        "ADD_COMMENTS",
        "DOWNLOAD_REPORT",
        "VIEW_RESEARCH",
        "VIEW_DEMO",
    ],
    "radiologist": [
        "VIEW_PATIENT",
        "RUN_PREDICTION",
        "REVIEW_CASE",
        "APPROVE_CASE",
        "ADD_NOTES",
        "ADD_COMMENTS",
        "DOWNLOAD_REPORT",
        "VIEW_RESEARCH",
        "VIEW_DEMO",
    ],
    "researcher": [
        "VIEW_PATIENT",
        "CREATE_PATIENT",
        "CREATE_CASE",
        "RUN_PREDICTION",
        "ADD_NOTES",
        "ADD_COMMENTS",
        "DOWNLOAD_REPORT",
        "VIEW_RESEARCH",
        "VIEW_DEMO",
    ],
    "nurse": [
        "VIEW_PATIENT",
        "CREATE_PATIENT",
        "CREATE_CASE",
        "ADD_NOTES",
        "ADD_COMMENTS",
        "VIEW_DEMO",
    ],
    "demo_user": ["VIEW_RESEARCH", "VIEW_DEMO"],
    "guest": ["VIEW_DEMO"],
}


class PermissionService:
    """Manages default and customized role permissions stored in SQLite."""

    @staticmethod
    def ensure_seeded(conn: sqlite3.Connection) -> None:
        existing = conn.execute("SELECT COUNT(*) FROM role_permissions").fetchone()
        if existing and int(existing[0]) > 0:
            return
        now_iso = datetime.now(timezone.utc).isoformat()
        for role, perms in DEFAULT_ROLE_PERMISSIONS.items():
            granted_set = set(perms)
            for perm in ALL_PERMISSIONS:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO role_permissions (role, permission, granted, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (role, perm, 1 if perm in granted_set else 0, now_iso),
                )

    @staticmethod
    def get_role_permissions(conn: sqlite3.Connection, role: str) -> List[str]:
        PermissionService.ensure_seeded(conn)
        role_norm = role.strip().lower()
        rows = conn.execute(
            "SELECT permission, granted FROM role_permissions WHERE role = ?",
            (role_norm,),
        ).fetchall()
        if not rows:
            return list(DEFAULT_ROLE_PERMISSIONS.get(role_norm, []))
        return sorted(str(r["permission"]) for r in rows if int(r["granted"]) == 1)

    @staticmethod
    def has_permission(conn: sqlite3.Connection, role: str, permission: str) -> bool:
        role_norm = role.strip().lower()
        if role_norm == "super_admin":
            return True
        perms: Set[str] = set(PermissionService.get_role_permissions(conn, role_norm))
        return permission.strip().upper() in perms

    @staticmethod
    def require_permission(conn: sqlite3.Connection, role: str, permission: str) -> None:
        if not PermissionService.has_permission(conn, role, permission):
            raise MammoSenseAPIError(
                detail=f"Role {role!r} lacks required permission '{permission}'.",
                status_code=403,
                error_code="PERMISSION_DENIED",
            )

    @staticmethod
    def get_permission_matrix(conn: sqlite3.Connection) -> Dict[str, Dict[str, List[str]] | List[str] | Dict[str, str]]:
        PermissionService.ensure_seeded(conn)
        rows = conn.execute("SELECT role, permission, granted FROM role_permissions").fetchall()
        matrix: Dict[str, List[str]] = {r: [] for r in DEFAULT_ROLE_PERMISSIONS}
        for row in rows:
            r = str(row["role"])
            if int(row["granted"]) == 1:
                matrix.setdefault(r, []).append(str(row["permission"]))
        for r in matrix:
            matrix[r] = sorted(matrix[r])
        return {
            "all_permissions": list(ALL_PERMISSIONS),
            "roles": matrix,
            "role_descriptions": dict(ROLE_DESCRIPTIONS),
        }

    @staticmethod
    def update_role_permissions(conn: sqlite3.Connection, role: str, permissions: List[str]) -> Dict[str, List[str] | str]:
        PermissionService.ensure_seeded(conn)
        role_norm = role.strip().lower()
        if role_norm not in DEFAULT_ROLE_PERMISSIONS:
            raise MammoSenseAPIError(
                detail=f"Unknown healthcare role: {role!r}.",
                status_code=422,
                error_code="INVALID_ROLE",
            )
        valid_set = set(ALL_PERMISSIONS)
        requested = {p.strip().upper() for p in permissions if p.strip()}
        invalid = requested - valid_set
        if invalid:
            raise MammoSenseAPIError(
                detail=f"Unsupported permissions: {', '.join(sorted(invalid))}.",
                status_code=422,
                error_code="INVALID_PERMISSION",
            )
        if role_norm == "super_admin":
            requested = set(ALL_PERMISSIONS)
        now_iso = datetime.now(timezone.utc).isoformat()
        for perm in ALL_PERMISSIONS:
            conn.execute(
                """
                INSERT INTO role_permissions (role, permission, granted, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(role, permission) DO UPDATE SET granted = excluded.granted, updated_at = excluded.updated_at
                """,
                (role_norm, perm, 1 if perm in requested else 0, now_iso),
            )
        return {"role": role_norm, "permissions": sorted(requested)}
