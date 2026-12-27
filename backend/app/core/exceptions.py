"""Typed API exceptions and FastAPI global error handlers for MammoSense."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .logging import get_logger

logger = get_logger("mammosense.exceptions")


class MammoSenseAPIError(Exception):
    """Base application exception with explicit HTTP status and machine-readable code."""

    def __init__(self, detail: str, status_code: int = 500, error_code: str = "INTERNAL_ERROR") -> None:
        super().__init__(detail)
        self.detail = detail
        self.status_code = status_code
        self.error_code = error_code


class PayloadValidationError(MammoSenseAPIError):
    """Raised when uploaded clinical/imaging payloads fail domain validation."""

    def __init__(self, detail: str, status_code: int = 422, error_code: str = "VALIDATION_ERROR") -> None:
        super().__init__(detail=detail, status_code=status_code, error_code=error_code)


class ResourceNotFoundError(MammoSenseAPIError):
    """Raised when a requested preset or resource does not exist."""

    def __init__(self, detail: str, error_code: str = "NOT_FOUND") -> None:
        super().__init__(detail=detail, status_code=404, error_code=error_code)


class ModelInferenceError(MammoSenseAPIError):
    """Raised when PyTorch model loading or live execution encounters an internal fault."""

    def __init__(self, detail: str, error_code: str = "INFERENCE_ERROR") -> None:
        super().__init__(detail=detail, status_code=500, error_code=error_code)


def _error_payload(request: Request, status_code: int, error_code: str, detail: object) -> dict:
    return {
        "detail": detail,
        "error_code": error_code,
        "status_code": status_code,
        "path": str(request.url.path),
        "request_id": getattr(request.state, "request_id", None),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def register_exception_handlers(app: FastAPI) -> None:
    """Attach centralized JSON exception handlers to the FastAPI instance."""

    @app.exception_handler(MammoSenseAPIError)
    async def _handle_domain_error(request: Request, exc: MammoSenseAPIError) -> JSONResponse:
        if exc.status_code >= 500:
            logger.error("Domain error [%s] on %s: %s", exc.error_code, request.url.path, exc.detail)
        else:
            logger.warning("Client error [%s] on %s: %s", exc.error_code, request.url.path, exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(request, exc.status_code, exc.error_code, exc.detail),
        )

    @app.exception_handler(HTTPException)
    async def _handle_http_error(request: Request, exc: HTTPException) -> JSONResponse:
        code = "BAD_REQUEST" if exc.status_code == 400 else "HTTP_ERROR"
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_payload(request, exc.status_code, code, exc.detail),
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_request_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=_error_payload(request, 422, "REQUEST_VALIDATION_ERROR", exc.errors()),
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s: %s", request.url.path, exc)
        return JSONResponse(
            status_code=500,
            content=_error_payload(request, 500, "INTERNAL_SERVER_ERROR", f"Internal server error: {exc}"),
        )
