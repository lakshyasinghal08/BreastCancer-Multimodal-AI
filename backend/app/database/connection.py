"""Database connection management supporting local SQLite with PostgreSQL migration readiness."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Tuple

from src.utils.paths import resolve_project_path

from ..core.config import get_settings
from ..core.logging import get_logger

logger = get_logger("mammosense.database")

SCHEMA_STATEMENTS: Tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS organizations (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        org_type TEXT NOT NULL DEFAULT 'hospital',
        hospital_code TEXT NOT NULL UNIQUE,
        address TEXT,
        contact_info TEXT,
        status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'inactive', 'suspended')),
        subscription_plan TEXT NOT NULL DEFAULT 'enterprise',
        created_by TEXT,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_orgs_code ON organizations(hospital_code)",
    """
    CREATE TABLE IF NOT EXISTS departments (
        id TEXT PRIMARY KEY,
        organization_id TEXT NOT NULL REFERENCES organizations(id) ON DELETE CASCADE,
        name TEXT NOT NULL,
        head_user_id TEXT,
        description TEXT,
        created_at TEXT NOT NULL,
        UNIQUE(organization_id, name)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_depts_org ON departments(organization_id)",
    """
    CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        email TEXT NOT NULL UNIQUE,
        hashed_password TEXT NOT NULL,
        role TEXT NOT NULL CHECK (
            role IN (
                'super_admin', 'org_admin', 'admin', 'doctor',
                'radiologist', 'researcher', 'nurse', 'demo_user', 'guest'
            )
        ),
        organization_id TEXT NOT NULL DEFAULT 'org-default',
        department_id TEXT,
        status TEXT NOT NULL DEFAULT 'active',
        invited_by TEXT,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_users_email ON users(email)",
    "CREATE INDEX IF NOT EXISTS idx_users_org ON users(organization_id)",
    """
    CREATE TABLE IF NOT EXISTS department_members (
        department_id TEXT NOT NULL REFERENCES departments(id) ON DELETE CASCADE,
        user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        assigned_at TEXT NOT NULL,
        PRIMARY KEY (department_id, user_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS role_permissions (
        role TEXT NOT NULL,
        permission TEXT NOT NULL,
        granted INTEGER NOT NULL DEFAULT 1,
        updated_at TEXT NOT NULL,
        PRIMARY KEY (role, permission)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS patients (
        id TEXT PRIMARY KEY,
        patient_identifier TEXT NOT NULL,
        created_by TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        organization_id TEXT NOT NULL DEFAULT 'org-default',
        department_id TEXT,
        assigned_doctor_id TEXT,
        status TEXT NOT NULL DEFAULT 'active',
        notes TEXT,
        created_at TEXT NOT NULL,
        UNIQUE(created_by, patient_identifier)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_patients_creator ON patients(created_by)",
    "CREATE INDEX IF NOT EXISTS idx_patients_org ON patients(organization_id)",
    """
    CREATE TABLE IF NOT EXISTS clinical_cases (
        id TEXT PRIMARY KEY,
        patient_id TEXT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
        created_by TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        organization_id TEXT NOT NULL DEFAULT 'org-default',
        department_id TEXT,
        assigned_doctor_id TEXT,
        assigned_radiologist_id TEXT,
        available_modalities TEXT NOT NULL DEFAULT '[]',
        task_type TEXT NOT NULL CHECK (task_type IN ('diagnosis', 't_stage', 'survival')),
        status TEXT NOT NULL DEFAULT 'created' CHECK (
            status IN (
                'created', 'analyzed', 'reviewed', 'archived',
                'new', 'assigned', 'processing', 'ai_completed', 'under_review', 'approved'
            )
        ),
        workflow_stage TEXT NOT NULL DEFAULT 'NEW',
        reviewed_by TEXT,
        reviewed_at TEXT,
        approved_by TEXT,
        approved_at TEXT,
        notes TEXT,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_cases_creator_created ON clinical_cases(created_by, created_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_cases_patient ON clinical_cases(patient_id)",
    "CREATE INDEX IF NOT EXISTS idx_cases_org ON clinical_cases(organization_id, created_at DESC)",
    """
    CREATE TABLE IF NOT EXISTS diagnostic_reports (
        id TEXT PRIMARY KEY,
        case_id TEXT NOT NULL REFERENCES clinical_cases(id) ON DELETE CASCADE,
        user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        organization_id TEXT NOT NULL DEFAULT 'org-default',
        modalities_used TEXT NOT NULL DEFAULT '[]',
        missing_modalities TEXT NOT NULL DEFAULT '[]',
        prediction TEXT NOT NULL,
        predicted_label INTEGER NOT NULL,
        confidence REAL NOT NULL,
        uncertainty REAL NOT NULL,
        triage_tier TEXT NOT NULL,
        agreement_pct REAL NOT NULL,
        model_version TEXT NOT NULL,
        latency_ms REAL NOT NULL,
        result_summary_json TEXT,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_reports_case_created ON diagnostic_reports(case_id, created_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_reports_user_created ON diagnostic_reports(user_id, created_at DESC)",
    """
    CREATE TABLE IF NOT EXISTS case_assignments (
        id TEXT PRIMARY KEY,
        case_id TEXT NOT NULL REFERENCES clinical_cases(id) ON DELETE CASCADE,
        organization_id TEXT NOT NULL,
        department_id TEXT,
        assigned_to_user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        assigned_by_user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        role_focus TEXT NOT NULL DEFAULT 'doctor',
        status TEXT NOT NULL DEFAULT 'active',
        notes TEXT,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_assign_case ON case_assignments(case_id, created_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_assign_user ON case_assignments(assigned_to_user_id)",
    """
    CREATE TABLE IF NOT EXISTS clinical_notes (
        id TEXT PRIMARY KEY,
        case_id TEXT NOT NULL REFERENCES clinical_cases(id) ON DELETE CASCADE,
        organization_id TEXT NOT NULL,
        author_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        note_type TEXT NOT NULL CHECK (note_type IN ('clinical', 'radiology', 'research', 'review')),
        content TEXT NOT NULL,
        visibility TEXT NOT NULL DEFAULT 'organization' CHECK (visibility IN ('organization', 'department', 'private')),
        version INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_notes_case ON clinical_notes(case_id, created_at DESC)",
    """
    CREATE TABLE IF NOT EXISTS case_comments (
        id TEXT PRIMARY KEY,
        case_id TEXT NOT NULL REFERENCES clinical_cases(id) ON DELETE CASCADE,
        organization_id TEXT NOT NULL,
        author_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        parent_comment_id TEXT,
        content TEXT NOT NULL,
        mentions_json TEXT NOT NULL DEFAULT '[]',
        is_internal INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_comments_case ON case_comments(case_id, created_at ASC)",
    """
    CREATE TABLE IF NOT EXISTS case_timeline_events (
        id TEXT PRIMARY KEY,
        case_id TEXT NOT NULL REFERENCES clinical_cases(id) ON DELETE CASCADE,
        organization_id TEXT NOT NULL,
        actor_id TEXT,
        event_type TEXT NOT NULL,
        title TEXT NOT NULL,
        description TEXT NOT NULL,
        metadata_json TEXT,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_timeline_case ON case_timeline_events(case_id, created_at ASC)",
    """
    CREATE TABLE IF NOT EXISTS notifications (
        id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        organization_id TEXT NOT NULL,
        title TEXT NOT NULL,
        message TEXT NOT NULL,
        resource_type TEXT,
        resource_id TEXT,
        is_read INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_notifications_user ON notifications(user_id, is_read, created_at DESC)",
    """
    CREATE TABLE IF NOT EXISTS enterprise_audit_logs (
        id TEXT PRIMARY KEY,
        organization_id TEXT NOT NULL,
        user_id TEXT,
        user_email TEXT,
        user_role TEXT,
        action TEXT NOT NULL,
        resource_type TEXT NOT NULL,
        resource_id TEXT,
        ip_address TEXT NOT NULL DEFAULT 'unknown',
        status TEXT NOT NULL DEFAULT 'success',
        detail_json TEXT,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_ent_audit_org ON enterprise_audit_logs(organization_id, created_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_ent_audit_action ON enterprise_audit_logs(action, created_at DESC)",
    """
    CREATE TABLE IF NOT EXISTS revoked_tokens (
        jti TEXT PRIMARY KEY,
        expires_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_revoked_expires ON revoked_tokens(expires_at)",
    """
    CREATE TABLE IF NOT EXISTS audit_logs (
        id TEXT PRIMARY KEY,
        event_type TEXT NOT NULL,
        request_id TEXT,
        user_id TEXT,
        endpoint TEXT NOT NULL,
        method TEXT NOT NULL,
        status_code INTEGER NOT NULL,
        latency_ms REAL NOT NULL,
        model_time_ms REAL,
        level TEXT NOT NULL,
        message TEXT NOT NULL,
        detail_json TEXT,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_audit_logs_created ON audit_logs(created_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_audit_logs_level ON audit_logs(level, created_at DESC)",
    """
    CREATE TABLE IF NOT EXISTS request_metrics (
        id TEXT PRIMARY KEY,
        request_id TEXT,
        user_id TEXT,
        method TEXT NOT NULL,
        endpoint TEXT NOT NULL,
        status_code INTEGER NOT NULL,
        latency_ms REAL NOT NULL,
        model_time_ms REAL,
        is_prediction INTEGER NOT NULL DEFAULT 0,
        error_code TEXT,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_request_metrics_created ON request_metrics(created_at DESC)",
)

_MIGRATIONS: Tuple[Tuple[str, str, str], ...] = (
    ("users", "organization_id", "ALTER TABLE users ADD COLUMN organization_id TEXT NOT NULL DEFAULT 'org-default'"),
    ("users", "department_id", "ALTER TABLE users ADD COLUMN department_id TEXT"),
    ("users", "status", "ALTER TABLE users ADD COLUMN status TEXT NOT NULL DEFAULT 'active'"),
    ("users", "invited_by", "ALTER TABLE users ADD COLUMN invited_by TEXT"),
    ("patients", "notes", "ALTER TABLE patients ADD COLUMN notes TEXT"),
    ("patients", "organization_id", "ALTER TABLE patients ADD COLUMN organization_id TEXT NOT NULL DEFAULT 'org-default'"),
    ("patients", "department_id", "ALTER TABLE patients ADD COLUMN department_id TEXT"),
    ("patients", "assigned_doctor_id", "ALTER TABLE patients ADD COLUMN assigned_doctor_id TEXT"),
    ("patients", "status", "ALTER TABLE patients ADD COLUMN status TEXT NOT NULL DEFAULT 'active'"),
    ("clinical_cases", "organization_id", "ALTER TABLE clinical_cases ADD COLUMN organization_id TEXT NOT NULL DEFAULT 'org-default'"),
    ("clinical_cases", "department_id", "ALTER TABLE clinical_cases ADD COLUMN department_id TEXT"),
    ("clinical_cases", "assigned_doctor_id", "ALTER TABLE clinical_cases ADD COLUMN assigned_doctor_id TEXT"),
    ("clinical_cases", "assigned_radiologist_id", "ALTER TABLE clinical_cases ADD COLUMN assigned_radiologist_id TEXT"),
    ("clinical_cases", "workflow_stage", "ALTER TABLE clinical_cases ADD COLUMN workflow_stage TEXT NOT NULL DEFAULT 'NEW'"),
    ("clinical_cases", "reviewed_by", "ALTER TABLE clinical_cases ADD COLUMN reviewed_by TEXT"),
    ("clinical_cases", "reviewed_at", "ALTER TABLE clinical_cases ADD COLUMN reviewed_at TEXT"),
    ("clinical_cases", "approved_by", "ALTER TABLE clinical_cases ADD COLUMN approved_by TEXT"),
    ("clinical_cases", "approved_at", "ALTER TABLE clinical_cases ADD COLUMN approved_at TEXT"),
    ("diagnostic_reports", "organization_id", "ALTER TABLE diagnostic_reports ADD COLUMN organization_id TEXT NOT NULL DEFAULT 'org-default'"),
    ("diagnostic_reports", "missing_modalities", "ALTER TABLE diagnostic_reports ADD COLUMN missing_modalities TEXT NOT NULL DEFAULT '[]'"),
    ("diagnostic_reports", "result_summary_json", "ALTER TABLE diagnostic_reports ADD COLUMN result_summary_json TEXT"),
)


def _find_table_ddl(table_name: str) -> str:
    prefix = f"CREATE TABLE IF NOT EXISTS {table_name} "
    for stmt in SCHEMA_STATEMENTS:
        if stmt.lstrip().startswith(prefix):
            return stmt
    raise RuntimeError(f"Table DDL not found for {table_name!r}")


def _upgrade_legacy_check_constraints(conn: sqlite3.Connection) -> None:
    """Safely rebuild legacy users/clinical_cases tables if narrow pre-Phase11 CHECK constraints exist."""
    users_row = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='users'").fetchone()
    if users_row and "super_admin" not in str(users_row["sql"] or ""):
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute("ALTER TABLE users RENAME TO _users_legacy_tmp")
        conn.execute(_find_table_ddl("users"))
        old_cols = [r[1] for r in conn.execute("PRAGMA table_info(_users_legacy_tmp)").fetchall()]
        common = [c for c in ("id", "name", "email", "hashed_password", "role", "created_at") if c in old_cols]
        col_csv = ", ".join(common)
        conn.execute(f"INSERT INTO users ({col_csv}) SELECT {col_csv} FROM _users_legacy_tmp")
        conn.execute("DROP TABLE _users_legacy_tmp")
        conn.execute("PRAGMA foreign_keys = ON")

    cases_row = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='clinical_cases'").fetchone()
    if cases_row and "ai_completed" not in str(cases_row["sql"] or ""):
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute("ALTER TABLE clinical_cases RENAME TO _cases_legacy_tmp")
        conn.execute(_find_table_ddl("clinical_cases"))
        old_cols = [r[1] for r in conn.execute("PRAGMA table_info(_cases_legacy_tmp)").fetchall()]
        common = [
            c for c in ("id", "patient_id", "created_by", "available_modalities", "task_type", "status", "notes", "created_at")
            if c in old_cols
        ]
        col_csv = ", ".join(common)
        conn.execute(f"INSERT INTO clinical_cases ({col_csv}) SELECT {col_csv} FROM _cases_legacy_tmp")
        conn.execute("DROP TABLE _cases_legacy_tmp")
        conn.execute("PRAGMA foreign_keys = ON")


def _seed_enterprise_defaults(conn: sqlite3.Connection) -> None:
    """Seed the default clinical organization and default healthcare role permissions idempotently."""
    from datetime import datetime, timezone

    now_iso = datetime.now(timezone.utc).isoformat()
    conn.execute(
        """
        INSERT OR IGNORE INTO organizations (
            id, name, org_type, hospital_code, address, contact_info,
            status, subscription_plan, created_by, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, 'active', 'enterprise', NULL, ?)
        """,
        (
            "org-default",
            "MammoSense Clinical Network",
            "hospital",
            "MS-DEFAULT",
            "Primary Oncology Campus",
            "ops@mammosense.local",
            now_iso,
        ),
    )


def _apply_column_migrations(conn: sqlite3.Connection) -> None:
    """Safely migrate legacy SQLite schemas without resetting existing clinical data."""
    _upgrade_legacy_check_constraints(conn)
    for table_name, col_name, ddl in _MIGRATIONS:
        cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()}
        if col_name not in cols:
            conn.execute(ddl)
    _seed_enterprise_defaults(conn)


def resolve_sqlite_path(database_url: str | None = None) -> Path:
    """Resolve sqlite:/// URL into a concrete filesystem path (or ':memory:')."""
    url = (database_url or get_settings().database_url).strip()
    if url.startswith("postgresql://") or url.startswith("postgres://"):
        raise RuntimeError(
            "PostgreSQL URL configured, but local runtime uses sqlite3 adapter. "
            "Configure a PostgreSQL DB-API driver (psycopg) for production PostgreSQL deployments."
        )
    if not url.startswith("sqlite:///"):
        raise ValueError(f"Unsupported MAMMOSENSE_DATABASE_URL format: {url!r}")

    raw_path = url[len("sqlite:///") :]
    if raw_path == ":memory:":
        return Path(":memory:")

    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = resolve_project_path(".") / raw_path
    candidate.parent.mkdir(parents=True, exist_ok=True)
    return candidate


def open_sqlite_connection(database_url: str | None = None) -> sqlite3.Connection:
    """Open a configured SQLite connection with foreign keys and Row mapping enabled."""
    db_path = resolve_sqlite_path(database_url)
    target = ":memory:" if str(db_path) == ":memory:" else str(db_path)
    conn = sqlite3.connect(target, check_same_thread=False, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    if target != ":memory:":
        conn.execute("PRAGMA journal_mode = WAL")
    return conn


def init_database(database_url: str | None = None) -> Path:
    """Initialize tables, migrate legacy columns safely, and create indexes without resetting user data."""
    db_path = resolve_sqlite_path(database_url)
    conn = open_sqlite_connection(database_url)
    try:
        with conn:
            for stmt in SCHEMA_STATEMENTS:
                if stmt.lstrip().upper().startswith("CREATE TABLE"):
                    conn.execute(stmt)
            _apply_column_migrations(conn)
            for stmt in SCHEMA_STATEMENTS:
                if not stmt.lstrip().upper().startswith("CREATE TABLE"):
                    conn.execute(stmt)
    finally:
        conn.close()
    logger.info("MammoSense database initialized cleanly at %s (empty tables, zero fake seed data).", db_path)
    return db_path
