"""FastAPI application entrypoint for MammoSense Clinical Decision Support System (CDSS).

Run cleanly from EITHER location:
    1) Project root: uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
    2) Inside backend/: uvicorn app.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Deque, Dict, Optional

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from .api import api_router
from .api.deps import get_cdss_service
from .auth.jwt import decode_access_token
from .core.config import get_settings
from .core.exceptions import register_exception_handlers
from .core.logging import get_logger, setup_logging
from .core.startup import run_startup_validation
from .database import init_database
from .services.observability_service import (
    decrement_in_flight,
    increment_in_flight,
    record_http_observation,
)


def get_service():
    """Backward-compatible helper delegating to API dependency provider."""
    return get_cdss_service()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    setup_logging(settings.log_level)
    log = get_logger("mammosense.main")
    log.info("Initializing MammoSense backend (%s, env=%s).", settings.app_version, settings.env)
    run_startup_validation()
    init_database(settings.database_url)
    get_cdss_service()
    yield


class _SlidingWindowRateLimiter:
    """Thread-safe per-client 60-second sliding-window API rate limiter."""

    def __init__(self, limit_per_minute: int) -> None:
        self.limit = int(limit_per_minute)
        self._lock = threading.Lock()
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)

    def check(self, client_key: str) -> tuple[bool, int]:
        if self.limit <= 0:
            return True, 0
        now = time.monotonic()
        cutoff = now - 60.0
        with self._lock:
            bucket = self._hits[client_key]
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.limit:
                return False, 0
            bucket.append(now)
            return True, max(0, self.limit - len(bucket))


def _extract_optional_user_id(request: Request) -> Optional[str]:
    auth_hdr = request.headers.get("authorization") or ""
    if not auth_hdr.lower().startswith("bearer "):
        return None
    token = auth_hdr[7:].strip()
    if not token:
        return None
    try:
        claims = decode_access_token(token)
        return str(claims.get("sub") or "") or None
    except Exception:
        return None


def create_app() -> FastAPI:
    """Construct and configure the MammoSense FastAPI application instance."""
    settings = get_settings()
    setup_logging(settings.log_level)
    req_logger = get_logger("mammosense.http")
    rate_limiter = _SlidingWindowRateLimiter(settings.rate_limit_per_minute)

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=settings.app_description,
        lifespan=lifespan,
    )

    application.add_middleware(GZipMiddleware, minimum_size=settings.gzip_minimum_size)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_origin_regex=settings.cors_origin_regex,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "Content-Disposition", "X-API-Version"],
    )

    @application.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = req_id
        request.state.model_time_ms = None
        request.state.error_code = None

        client_ip = (
            request.headers.get("x-forwarded-for", "").split(",")[0].strip()
            or (request.client.host if request.client else "unknown")
        )
        user_id = _extract_optional_user_id(request)
        path = request.url.path

        # Skip rate limiting for health/readiness/root probes and CORS preflight requests
        is_rate_checked = (
            rate_limiter.limit > 0
            and request.method != "OPTIONS"
            and path not in {"/health", "/ready", "/", "/api/v1/health", "/api/v2/health"}
        )
        remaining = rate_limiter.limit
        if is_rate_checked:
            allowed, remaining = rate_limiter.check(client_ip)
            if not allowed:
                req_logger.warning(
                    "Rate limit exceeded method=%s path=%s client=%s req_id=%s",
                    request.method,
                    path,
                    client_ip,
                    req_id,
                )
                return JSONResponse(
                    status_code=429,
                    content={
                        "detail": "Rate limit exceeded. Please wait before retrying.",
                        "error_code": "RATE_LIMIT_EXCEEDED",
                        "request_id": req_id,
                        "trace_id": req_id,
                    },
                    headers={
                        "Retry-After": "60",
                        "X-RateLimit-Limit": str(rate_limiter.limit),
                        "X-RateLimit-Remaining": "0",
                        "X-Request-ID": req_id,
                    },
                )

        increment_in_flight()
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            decrement_in_flight()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        api_version_hdr = "v2" if path.startswith("/api/v2") else "v1"

        response.headers["X-Request-ID"] = req_id
        response.headers["X-API-Version"] = api_version_hdr
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-XSS-Protection"] = "1; mode=block"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        if request.headers.get("x-forwarded-proto", "").lower() == "https":
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        if is_rate_checked:
            response.headers["X-RateLimit-Limit"] = str(rate_limiter.limit)
            response.headers["X-RateLimit-Remaining"] = str(remaining)
        if any(
            prefix in path
            for prefix in ("/auth", "/patients", "/cases", "/reports", "/explainability", "/workspace", "/predict", "/logs", "/admin", "/monitoring")
        ):
            response.headers["Cache-Control"] = "no-store, max-age=0"

        model_time = getattr(request.state, "model_time_ms", None)
        err_code = getattr(request.state, "error_code", None)
        record_http_observation(
            request_id=req_id,
            user_id=user_id,
            method=request.method,
            endpoint=path,
            status_code=response.status_code,
            latency_ms=elapsed_ms,
            model_time_ms=model_time,
            error_code=err_code,
            database_url=None,
        )

        log_fn = req_logger.warning if response.status_code >= 400 else req_logger.info
        log_fn(
            "%s %s -> %d (%.1f ms) req_id=%s user=%s",
            request.method,
            path,
            response.status_code,
            elapsed_ms,
            req_id,
            user_id or "anon",
        )
        return response

    register_exception_handlers(application)
    # 1. Backward-compatible root endpoints (/health, /predict, /auth/*, etc.)
    application.include_router(api_router)
    # 2. Versioned /api/v1 & forward-compatible /api/v2 prefixes
    application.include_router(api_router, prefix="/api/v1", tags=["API v1"])
    application.include_router(api_router, prefix="/api/v2", tags=["API v2"])
    return application


app = create_app()
