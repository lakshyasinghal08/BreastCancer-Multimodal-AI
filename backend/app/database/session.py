"""Request-scoped database connection session provider for FastAPI."""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from typing import Generator, Set

from .connection import init_database, open_sqlite_connection, resolve_sqlite_path

_INIT_LOCK = threading.Lock()
_INITIALIZED_PATHS: Set[str] = set()


def reset_initialized_cache() -> None:
    """Clear initialized DB cache (useful when tests swap MAMMOSENSE_DATABASE_URL)."""
    with _INIT_LOCK:
        _INITIALIZED_PATHS.clear()


@contextmanager
def db_session_scope(database_url: str | None = None) -> Generator[sqlite3.Connection, None, None]:
    """Yield an isolated database connection committing on clean exit and closing afterwards."""
    resolved = str(resolve_sqlite_path(database_url))
    with _INIT_LOCK:
        if resolved not in _INITIALIZED_PATHS:
            init_database(database_url)
            if resolved != ":memory:":
                _INITIALIZED_PATHS.add(resolved)

    conn = open_sqlite_connection(database_url)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def get_db() -> Generator[sqlite3.Connection, None, None]:
    """FastAPI dependency yielding a request-scoped database connection."""
    with db_session_scope() as conn:
        yield conn
