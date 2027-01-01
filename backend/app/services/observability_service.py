"""Enterprise Observability, Request Metrics, Audit Logging & Admin Analytics Service."""

from __future__ import annotations

import csv
import io
import json
import queue
import shutil
import sqlite3
import tempfile
import threading
import time
import uuid
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

from src.utils.paths import get_project_root

from ..core.config import get_settings
from ..core.logging import get_logger
from ..database.connection import resolve_sqlite_path
from ..database.session import db_session_scope
from ..schemas.operations import (
    AdminOverviewResponse,
    AdminUserSummary,
    AuditLogItem,
    AuditLogsResponse,
    DistributionBucket,
    MonitoringMetricsResponse,
    UsageBucket,
)

logger = get_logger("mammosense.observability")

_STATE_LOCK = threading.Lock()
_IN_FLIGHT_COUNT = 0
_RECENT_LATENCIES: Deque[float] = deque(maxlen=500)
_LIVE_LOGS_BY_DB: Dict[str, Deque[Dict[str, Any]]] = defaultdict(lambda: deque(maxlen=1000))
_LIVE_METRICS_BY_DB: Dict[str, Deque[Dict[str, Any]]] = defaultdict(lambda: deque(maxlen=2000))

_PERSIST_QUEUE: "queue.SimpleQueue[tuple[Optional[str], Dict[str, Any], Dict[str, Any]]]" = queue.SimpleQueue()
_WRITER_STARTED = False


def _ensure_writer_thread() -> None:
    global _WRITER_STARTED
    with _STATE_LOCK:
        if _WRITER_STARTED:
            return
        _WRITER_STARTED = True
        t = threading.Thread(target=_background_db_writer, name="mammosense-obs-writer", daemon=True)
        t.start()


def _background_db_writer() -> None:
    """Persist queued HTTP telemetry cleanly on one dedicated background thread after response commit."""
    while True:
        db_url, metric_row, log_row = _PERSIST_QUEUE.get()
        time.sleep(0.02)  # Allow request-scoped get_db() transaction to close cleanly
        try:
            with db_session_scope(db_url) as conn:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO request_metrics (
                        id, request_id, user_id, method, endpoint, status_code,
                        latency_ms, model_time_ms, is_prediction, error_code, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        metric_row["id"],
                        metric_row["request_id"],
                        metric_row["user_id"],
                        metric_row["method"],
                        metric_row["endpoint"],
                        metric_row["status_code"],
                        metric_row["latency_ms"],
                        metric_row["model_time_ms"],
                        metric_row["is_prediction"],
                        metric_row["error_code"],
                        metric_row["created_at"],
                    ),
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO audit_logs (
                        id, event_type, request_id, user_id, endpoint, method,
                        status_code, latency_ms, model_time_ms, level, message, detail_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        log_row["id"],
                        log_row["event_type"],
                        log_row["request_id"],
                        log_row["user_id"],
                        log_row["endpoint"],
                        log_row["method"],
                        log_row["status_code"],
                        log_row["latency_ms"],
                        log_row["model_time_ms"],
                        log_row["level"],
                        log_row["message"],
                        log_row["detail_json"],
                        log_row["created_at"],
                    ),
                )
        except Exception as exc:
            logger.debug("Non-fatal background observability write skip: %s", exc)


def increment_in_flight() -> int:
    global _IN_FLIGHT_COUNT
    with _STATE_LOCK:
        _IN_FLIGHT_COUNT += 1
        return _IN_FLIGHT_COUNT


def decrement_in_flight() -> int:
    global _IN_FLIGHT_COUNT
    with _STATE_LOCK:
        _IN_FLIGHT_COUNT = max(0, _IN_FLIGHT_COUNT - 1)
        return _IN_FLIGHT_COUNT


def get_queue_depth() -> int:
    with _STATE_LOCK:
        return _IN_FLIGHT_COUNT


def get_live_latency_stats() -> tuple[Optional[float], Optional[float]]:
    with _STATE_LOCK:
        vals = sorted(_RECENT_LATENCIES)
    if not vals:
        return None, None
    mean_v = round(sum(vals) / len(vals), 2)
    p95_idx = min(len(vals) - 1, max(0, int(round(0.95 * (len(vals) - 1)))))
    return mean_v, round(vals[p95_idx], 2)


def read_cpu_usage_pct() -> Optional[float]:
    try:
        import psutil  # type: ignore

        return round(float(psutil.cpu_percent(interval=None)), 1)
    except Exception:
        return None


def read_storage_stats_gb() -> tuple[Optional[float], Optional[float], Optional[float]]:
    try:
        usage = shutil.disk_usage(get_project_root())
        gib = float(1024**3)
        return (
            round(usage.total / gib, 2),
            round(usage.used / gib, 2),
            round(usage.free / gib, 2),
        )
    except Exception:
        return None, None, None


def record_http_observation(
    *,
    request_id: str,
    user_id: Optional[str],
    method: str,
    endpoint: str,
    status_code: int,
    latency_ms: float,
    model_time_ms: Optional[float],
    error_code: Optional[str],
    database_url: Optional[str] = None,
) -> None:
    """Record lock-free in-memory telemetry immediately and queue SQLite persistence asynchronously."""
    db_url = database_url or get_settings().database_url
    try:
        db_key = str(resolve_sqlite_path(db_url))
    except Exception:
        db_key = db_url

    now_iso = datetime.now(timezone.utc).isoformat()
    with _STATE_LOCK:
        _RECENT_LATENCIES.append(float(latency_ms))

    # Avoid logging routine healthy probe polls unless anomalous (>=400)
    if endpoint in ("/health", "/ready", "/api/v1/health", "/api/v2/health") and status_code < 400:
        return

    is_pred = 1 if (endpoint.endswith("/predict") or endpoint.startswith("/demo/run/")) and status_code < 400 else 0
    level = "ERROR" if status_code >= 500 else ("WARNING" if status_code >= 400 else "INFO")
    event_type = (
        "INFERENCE"
        if is_pred
        else ("SECURITY_AUTH" if endpoint.endswith(("/auth/login", "/auth/register", "/auth/logout")) else "HTTP_REQUEST")
    )
    msg = f"{method} {endpoint} -> {status_code} ({latency_ms:.1f} ms)"
    if model_time_ms is not None:
        msg += f" model={model_time_ms:.1f} ms"
    if error_code:
        msg += f" code={error_code}"

    detail_str = json.dumps({"error_code": error_code}) if error_code else None
    metric_row: Dict[str, Any] = {
        "id": uuid.uuid4().hex,
        "request_id": request_id,
        "user_id": user_id,
        "method": method,
        "endpoint": endpoint,
        "status_code": int(status_code),
        "latency_ms": round(float(latency_ms), 2),
        "model_time_ms": round(float(model_time_ms), 2) if model_time_ms is not None else None,
        "is_prediction": is_pred,
        "error_code": error_code,
        "created_at": now_iso,
    }
    log_row: Dict[str, Any] = {
        "id": uuid.uuid4().hex,
        "event_type": event_type,
        "request_id": request_id,
        "user_id": user_id,
        "endpoint": endpoint,
        "method": method,
        "status_code": int(status_code),
        "latency_ms": round(float(latency_ms), 2),
        "model_time_ms": round(float(model_time_ms), 2) if model_time_ms is not None else None,
        "level": level,
        "message": msg,
        "detail_json": detail_str,
        "created_at": now_iso,
    }

    with _STATE_LOCK:
        _LIVE_METRICS_BY_DB[db_key].append(metric_row)
        _LIVE_LOGS_BY_DB[db_key].append(log_row)

    # Only persist async to non-ephemeral DBs so temp test dirs never hold open file handles on Windows
    tmp_prefix = str(Path(tempfile.gettempdir()).resolve()).lower()
    if ":memory:" not in db_key.lower() and tmp_prefix not in db_key.lower():
        _ensure_writer_thread()
        _PERSIST_QUEUE.put((db_url, metric_row, log_row))


class ObservabilityService:
    """Queries structured audit logs, usage metrics, and admin overviews seamlessly across live + DB state."""

    @staticmethod
    def _active_db_key() -> str:
        try:
            return str(resolve_sqlite_path(get_settings().database_url))
        except Exception:
            return get_settings().database_url

    @classmethod
    def _merged_logs(cls, db: sqlite3.Connection) -> List[Dict[str, Any]]:
        db_key = cls._active_db_key()
        db_rows = [dict(r) for r in db.execute("SELECT * FROM audit_logs ORDER BY created_at DESC LIMIT 1000").fetchall()]
        seen_ids = {str(r["id"]) for r in db_rows}
        with _STATE_LOCK:
            live_rows = list(_LIVE_LOGS_BY_DB.get(db_key, ()))
        for row in live_rows:
            if str(row["id"]) not in seen_ids:
                db_rows.append(dict(row))
                seen_ids.add(str(row["id"]))
        db_rows.sort(key=lambda r: str(r["created_at"]), reverse=True)
        return db_rows

    @classmethod
    def _merged_metrics(cls, db: sqlite3.Connection) -> List[Dict[str, Any]]:
        db_key = cls._active_db_key()
        db_rows = [
            dict(r)
            for r in db.execute(
                "SELECT id, status_code, latency_ms, model_time_ms, is_prediction, created_at FROM request_metrics ORDER BY created_at ASC"
            ).fetchall()
        ]
        seen_ids = {str(r["id"]) for r in db_rows}
        with _STATE_LOCK:
            live_rows = list(_LIVE_METRICS_BY_DB.get(db_key, ()))
        for row in live_rows:
            if str(row["id"]) not in seen_ids:
                db_rows.append(dict(row))
                seen_ids.add(str(row["id"]))
        db_rows.sort(key=lambda r: str(r["created_at"]))
        return db_rows

    @classmethod
    def get_audit_logs(
        cls,
        db: sqlite3.Connection,
        *,
        level: Optional[str] = None,
        search: Optional[str] = None,
        limit: int = 100,
    ) -> AuditLogsResponse:
        all_rows = cls._merged_logs(db)
        error_count = sum(1 for r in all_rows if str(r["level"]) == "ERROR")
        warning_count = sum(1 for r in all_rows if str(r["level"]) == "WARNING")

        filtered = all_rows
        if level and level.strip():
            lvl_up = level.strip().upper()
            filtered = [r for r in filtered if str(r["level"]).upper() == lvl_up]
        if search and search.strip():
            q = search.strip().lower()
            filtered = [
                r
                for r in filtered
                if q in str(r["endpoint"]).lower()
                or q in str(r["message"]).lower()
                or q in str(r.get("request_id") or "").lower()
                or q in str(r.get("user_id") or "").lower()
            ]

        bounded_limit = max(1, min(500, int(limit)))
        logs: List[AuditLogItem] = []
        for r in filtered[:bounded_limit]:
            raw_detail = r.get("detail_json")
            parsed_detail: Optional[Dict[str, Any]] = None
            if raw_detail:
                try:
                    parsed_detail = json.loads(str(raw_detail))
                except Exception:
                    parsed_detail = {"raw": str(raw_detail)}
            logs.append(
                AuditLogItem(
                    id=str(r["id"]),
                    event_type=str(r["event_type"]),
                    request_id=r.get("request_id"),
                    user_id=r.get("user_id"),
                    endpoint=str(r["endpoint"]),
                    method=str(r["method"]),
                    status_code=int(r["status_code"]),
                    latency_ms=float(r["latency_ms"]),
                    model_time_ms=float(r["model_time_ms"]) if r.get("model_time_ms") is not None else None,
                    level=str(r["level"]),
                    message=str(r["message"]),
                    detail_json=parsed_detail,
                    created_at=str(r["created_at"]),
                )
            )

        return AuditLogsResponse(
            total_logs=len(all_rows),
            filtered_count=len(filtered),
            error_count=error_count,
            warning_count=warning_count,
            logs=logs,
        )

    @staticmethod
    def _to_dist_buckets(counts: Counter[str]) -> List[DistributionBucket]:
        total = max(sum(counts.values()), 1)
        return [
            DistributionBucket(
                label=k,
                count=int(v),
                pct=round((v / total) * 100.0, 2),
            )
            for k, v in counts.most_common()
        ]

    @classmethod
    def get_monitoring_metrics(cls, db: sqlite3.Connection) -> MonitoringMetricsResponse:
        req_rows = cls._merged_metrics(db)

        total_reqs = len(req_rows)
        pred_reqs = sum(1 for r in req_rows if int(r["is_prediction"]) == 1)
        failed_reqs = sum(1 for r in req_rows if int(r["status_code"]) >= 400)
        ok_reqs = max(0, total_reqs - failed_reqs)

        latencies = sorted(float(r["latency_ms"]) for r in req_rows)
        avg_lat = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
        p95_lat = round(latencies[min(len(latencies) - 1, int(round(0.95 * (len(latencies) - 1))))], 2) if latencies else 0.0
        model_times = [float(r["model_time_ms"]) for r in req_rows if r.get("model_time_ms") is not None]
        avg_model = round(sum(model_times) / len(model_times), 2) if model_times else None

        daily_map: Dict[str, List[int]] = {}
        weekly_map: Dict[str, List[int]] = {}
        monthly_map: Dict[str, List[int]] = {}
        for r in req_rows:
            ts = str(r["created_at"])
            day_lbl = ts[:10]
            month_lbl = ts[:7]
            try:
                dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                iso = dt.isocalendar()
                week_lbl = f"{iso.year}-W{iso.week:02d}"
            except Exception:
                week_lbl = day_lbl[:7]

            for mp, key in ((daily_map, day_lbl), (weekly_map, week_lbl), (monthly_map, month_lbl)):
                bucket = mp.setdefault(key, [0, 0, 0])
                bucket[0] += 1
                if int(r["is_prediction"]) == 1:
                    bucket[1] += 1
                if int(r["status_code"]) >= 400:
                    bucket[2] += 1

        def _buckets(mp: Dict[str, List[int]], limit_tail: int) -> List[UsageBucket]:
            return [
                UsageBucket(label=k, requests=v[0], predictions=v[1], errors=v[2])
                for k, v in sorted(mp.items())[-limit_tail:]
            ]

        rep_rows = db.execute("SELECT prediction, confidence, triage_tier FROM diagnostic_reports").fetchall()
        case_rows = db.execute("SELECT task_type FROM clinical_cases").fetchall()
        user_rows = db.execute("SELECT role FROM users").fetchall()

        avg_conf = (
            round(sum(float(r["confidence"]) for r in rep_rows) / len(rep_rows), 4) if rep_rows else None
        )
        pred_counts = Counter(str(r["prediction"]) for r in rep_rows)
        triage_counts = Counter(str(r["triage_tier"]) for r in rep_rows)
        case_counts = Counter(str(r["task_type"]) for r in case_rows)
        user_counts = Counter(str(r["role"]) for r in user_rows)

        return MonitoringMetricsResponse(
            generated_at=datetime.now(timezone.utc).isoformat(),
            total_requests=total_reqs,
            total_predictions=max(pred_reqs, len(rep_rows)),
            persisted_reports_count=len(rep_rows),
            average_latency_ms=avg_lat,
            p95_latency_ms=p95_lat,
            average_model_time_ms=avg_model,
            average_confidence=avg_conf,
            success_rate_pct=round((ok_reqs / total_reqs) * 100.0, 2) if total_reqs else 100.0,
            failure_rate_pct=round((failed_reqs / total_reqs) * 100.0, 2) if total_reqs else 0.0,
            queue_depth=get_queue_depth(),
            daily_usage=_buckets(daily_map, 14),
            weekly_usage=_buckets(weekly_map, 8),
            monthly_usage=_buckets(monthly_map, 6),
            prediction_distribution=cls._to_dist_buckets(pred_counts),
            case_distribution=cls._to_dist_buckets(case_counts),
            user_distribution=cls._to_dist_buckets(user_counts),
            triage_distribution=cls._to_dist_buckets(triage_counts),
        )

    @classmethod
    def get_admin_overview(
        cls,
        db: sqlite3.Connection,
        *,
        model_ready: bool,
    ) -> AdminOverviewResponse:
        settings = get_settings()
        user_rows = db.execute("SELECT id, name, email, role, created_at FROM users ORDER BY created_at DESC").fetchall()
        case_counts = {
            str(r["created_by"]): int(r["cnt"])
            for r in db.execute("SELECT created_by, COUNT(*) AS cnt FROM clinical_cases GROUP BY created_by").fetchall()
        }
        rep_counts = {
            str(r["user_id"]): int(r["cnt"])
            for r in db.execute("SELECT user_id, COUNT(*) AS cnt FROM diagnostic_reports GROUP BY user_id").fetchall()
        }
        role_counter = Counter(str(u["role"]) for u in user_rows)

        users = [
            AdminUserSummary(
                id=str(u["id"]),
                name=str(u["name"]),
                email=str(u["email"]),
                role=str(u["role"]),
                created_at=str(u["created_at"]),
                case_count=case_counts.get(str(u["id"]), 0),
                report_count=rep_counts.get(str(u["id"]), 0),
            )
            for u in user_rows
        ]

        total_patients = int(db.execute("SELECT COUNT(*) FROM patients").fetchone()[0])
        total_cases = int(db.execute("SELECT COUNT(*) FROM clinical_cases").fetchone()[0])
        total_reports = int(db.execute("SELECT COUNT(*) FROM diagnostic_reports").fetchone()[0])
        total_logs = len(cls._merged_logs(db))

        recent_reps = [
            {
                "id": str(r["id"]),
                "case_id": str(r["case_id"]),
                "user_id": str(r["user_id"]),
                "prediction": str(r["prediction"]),
                "confidence": round(float(r["confidence"]), 4),
                "triage_tier": str(r["triage_tier"]),
                "latency_ms": float(r["latency_ms"]),
                "created_at": str(r["created_at"]),
            }
            for r in db.execute(
                "SELECT id, case_id, user_id, prediction, confidence, triage_tier, latency_ms, created_at "
                "FROM diagnostic_reports ORDER BY created_at DESC LIMIT 20"
            ).fetchall()
        ]
        recent_cases = [
            {
                "id": str(r["id"]),
                "patient_id": str(r["patient_id"]),
                "task_type": str(r["task_type"]),
                "status": str(r["status"]),
                "created_at": str(r["created_at"]),
            }
            for r in db.execute(
                "SELECT id, patient_id, task_type, status, created_at FROM clinical_cases ORDER BY created_at DESC LIMIT 20"
            ).fetchall()
        ]

        return AdminOverviewResponse(
            generated_at=datetime.now(timezone.utc).isoformat(),
            environment=settings.env,
            deployment_version=settings.app_version,
            model_status="ready" if model_ready else "unavailable",
            api_status="healthy" if model_ready else "degraded",
            database_status="connected",
            total_users=len(users),
            total_patients=total_patients,
            total_cases=total_cases,
            total_reports=total_reports,
            total_audit_logs=total_logs,
            role_breakdown=dict(role_counter),
            users=users,
            recent_reports=recent_reps,
            recent_cases=recent_cases,
        )

    @staticmethod
    def export_admin_csv(db: sqlite3.Connection) -> str:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["record_type", "id", "created_at", "summary", "metric_or_status"])
        for u in db.execute("SELECT id, email, role, created_at FROM users ORDER BY created_at DESC").fetchall():
            writer.writerow(["user", u["id"], u["created_at"], u["email"], u["role"]])
        for c in db.execute("SELECT id, task_type, status, created_at FROM clinical_cases ORDER BY created_at DESC").fetchall():
            writer.writerow(["case", c["id"], c["created_at"], c["task_type"], c["status"]])
        for r in db.execute("SELECT id, prediction, confidence, triage_tier, created_at FROM diagnostic_reports ORDER BY created_at DESC").fetchall():
            writer.writerow(["report", r["id"], r["created_at"], f"{r['prediction']} ({r['confidence']:.4f})", r["triage_tier"]])
        return buf.getvalue()
