"""FastAPI application entrypoint for MammoSense Clinical Decision Support System (CDSS).

Run cleanly from EITHER location:
    1) Project root: uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
    2) Inside backend/: uvicorn app.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from collections import defaultdict, deque
from contextlib import asynccontextmanager
import threading
import time
from typing import Deque, Dict
import uuid

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse

from .api import api_router
from .api.deps import get_cdss_service
from .core.config import get_settings
from .core.exceptions import register_exception_handlers
from .core.logging import get_logger, setup_logging
from .database import init_database


def get_service():
    """Backward-compatible helper delegating to API dependency provider."""
    return get_cdss_service()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    setup_logging(settings.log_level)
    log = get_logger("mammosense.main")
    log.info("Initializing MammoSense backend (%s, env=%s).", settings.app_version, settings.env)
    if settings.env.lower() == "production" and settings.uses_default_jwt_secret:
        log.warning(
            "MAMMOSENSE_JWT_SECRET is using the fallback dev key while MAMMOSENSE_ENV=production; "
            "set a dedicated 32+ char secret in cloud environments."
        )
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
        expose_headers=["X-Request-ID", "Content-Disposition"],
    )

    @application.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = req_id
        client_ip = (
            request.headers.get("x-forwarded-for", "").split(",")[0].strip()
            or (request.client.host if request.client else "unknown")
        )

        # Skip rate limiting for health probes and CORS preflight requests
        is_rate_checked = (
            rate_limiter.limit > 0
            and request.method != "OPTIONS"
            and request.url.path not in {"/health", "/"}
        )
        remaining = rate_limiter.limit
        if is_rate_checked:
            allowed, remaining = rate_limiter.check(client_ip)
            if not allowed:
                req_logger.warning(
                    "Rate limit exceeded method=%s path=%s client=%s req_id=%s",
                    request.method,
                    request.url.path,
                    client_ip,
                    req_id,
                )
                return JSONResponse(
                    status_code=429,
                    content={
                        "detail": "Rate limit exceeded. Please wait before retrying.",
                        "error_code": "RATE_LIMIT_EXCEEDED",
                        "request_id": req_id,
                    },
                    headers={
                        "Retry-After": "60",
                        "X-RateLimit-Limit": str(rate_limiter.limit),
                        "X-RateLimit-Remaining": "0",
                        "X-Request-ID": req_id,
                    },
                )

        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        if request.headers.get("x-forwarded-proto", "").lower() == "https":
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        if is_rate_checked:
            response.headers["X-RateLimit-Limit"] = str(rate_limiter.limit)
            response.headers["X-RateLimit-Remaining"] = str(remaining)
        if any(
            request.url.path.startswith(prefix)
            for prefix in ("/auth", "/patients", "/cases", "/reports", "/explainability", "/workspace", "/predict")
        ):
            response.headers["Cache-Control"] = "no-store, max-age=0"
        log_fn = req_logger.warning if response.status_code >= 400 else req_logger.info
        log_fn("%s %s -> %d (%.1f ms) req_id=%s", request.method, request.url.path, response.status_code, elapsed_ms, req_id)
        return response

    register_exception_handlers(application)
    application.include_router(api_router)
    return application


app = create_app()
