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
    CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        email TEXT NOT NULL UNIQUE,
        hashed_password TEXT NOT NULL,
        role TEXT NOT NULL CHECK (role IN ('doctor', 'researcher', 'admin')),
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_users_email ON users(email)",
    """
    CREATE TABLE IF NOT EXISTS patients (
        id TEXT PRIMARY KEY,
        patient_identifier TEXT NOT NULL,
        created_by TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        notes TEXT,
        created_at TEXT NOT NULL,
        UNIQUE(created_by, patient_identifier)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_patients_creator ON patients(created_by)",
    """
    CREATE TABLE IF NOT EXISTS clinical_cases (
        id TEXT PRIMARY KEY,
        patient_id TEXT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
        created_by TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        available_modalities TEXT NOT NULL DEFAULT '[]',
        task_type TEXT NOT NULL CHECK (task_type IN ('diagnosis', 't_stage', 'survival')),
        status TEXT NOT NULL DEFAULT 'created' CHECK (status IN ('created', 'analyzed', 'reviewed', 'archived')),
        notes TEXT,
        created_at TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_cases_creator_created ON clinical_cases(created_by, created_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_cases_patient ON clinical_cases(patient_id)",
    """
    CREATE TABLE IF NOT EXISTS diagnostic_reports (
        id TEXT PRIMARY KEY,
        case_id TEXT NOT NULL REFERENCES clinical_cases(id) ON DELETE CASCADE,
        user_id TEXT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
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
    ("patients", "notes", "ALTER TABLE patients ADD COLUMN notes TEXT"),
    ("diagnostic_reports", "missing_modalities", "ALTER TABLE diagnostic_reports ADD COLUMN missing_modalities TEXT NOT NULL DEFAULT '[]'"),
    ("diagnostic_reports", "result_summary_json", "ALTER TABLE diagnostic_reports ADD COLUMN result_summary_json TEXT"),
)


def _apply_column_migrations(conn: sqlite3.Connection) -> None:
    """Safely add Phase 3 columns to pre-existing SQLite databases without resetting user data."""
    for table_name, col_name, ddl in _MIGRATIONS:
        cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table_name})").fetchall()}
        if col_name not in cols:
            conn.execute(ddl)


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
    """Initialize empty database tables cleanly with zero seeded fake records."""
    db_path = resolve_sqlite_path(database_url)
    conn = open_sqlite_connection(database_url)
    try:
        with conn:
            for stmt in SCHEMA_STATEMENTS:
                conn.execute(stmt)
            _apply_column_migrations(conn)
    finally:
        conn.close()
    logger.info("MammoSense database initialized cleanly at %s (empty tables, zero fake seed data).", db_path)
    return db_path
