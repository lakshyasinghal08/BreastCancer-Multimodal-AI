"""FastAPI application entrypoint for MammoSense Clinical Decision Support System (CDSS).

Run cleanly from EITHER location:
    1) Project root: uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
    2) Inside backend/: uvicorn app.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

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


def create_app() -> FastAPI:
    """Construct and configure the MammoSense FastAPI application instance."""
    settings = get_settings()
    setup_logging(settings.log_level)
    req_logger = get_logger("mammosense.http")

    application = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=settings.app_description,
        lifespan=lifespan,
    )

    cors_kwargs = {
        "allow_origins": list(settings.cors_origins),
        "allow_credentials": True,
        "allow_methods": ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        "allow_headers": ["*"],
        "expose_headers": ["X-Request-ID", "Content-Disposition"],
    }
    if settings.cors_origin_regex:
        cors_kwargs["allow_origin_regex"] = settings.cors_origin_regex
    application.add_middleware(CORSMiddleware, **cors_kwargs)

    @application.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        request.state.request_id = req_id
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        response.headers["X-Request-ID"] = req_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        if any(
            request.url.path.startswith(prefix)
            for prefix in ("/auth", "/patients", "/cases", "/reports", "/explainability", "/workspace", "/predict")
        ):
            response.headers["Cache-Control"] = "no-store, max-age=0"
        req_logger.debug("%s %s -> %d (%.1f ms)", request.method, request.url.path, response.status_code, elapsed_ms)
        return response

    register_exception_handlers(application)
    application.include_router(api_router)
    return application


app = create_app()
