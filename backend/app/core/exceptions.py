"""Typed API exceptions and FastAPI global error handlers with structured recovery metadata."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .logging import get_logger

logger = get_logger("mammosense.exceptions")

_RECOVERY_SUGGESTIONS: Dict[str, str] = {
    "RATE_LIMIT_EXCEEDED": "Wait 60 seconds before retrying and reduce polling frequency.",
    "AUTH_REQUIRED": "Sign in or include a valid Authorization: Bearer <token> header.",
    "INVALID_CREDENTIALS": "Verify email and password, or register a new clinical operator account.",
    "ROLE_FORBIDDEN": "Sign in with an account carrying the required RBAC role (e.g., admin).",
    "REPORT_NOT_FOUND": "Check the diagnostic report ID in Reports History before retrying.",
    "CASE_NOT_FOUND": "Check the clinical case ID in Cases Registry before retrying.",
    "PATIENT_NOT_FOUND": "Register or select an existing patient before creating a case.",
    "EMPTY_SUBMISSION": "Upload at least one image scan or supply tabular clinical/EHR/genomic values.",
    "INVALID_MODALITY_KEY": "Supply valid modality keys: mammography, ultrasound, histopathology, mri, clinical, ehr, rna_cnv.",
    "PATH_TRAVERSAL_BLOCKED": "Use clean relative identifiers without parent directory ('..') segments.",
    "RESEARCH_ARTIFACT_UNAVAILABLE": "Verify outputs/final_experiments/ files are present on disk and retry.",
    "MODEL_UNAVAILABLE": "Confirm checkpoint files exist under outputs/final_experiments/ and check /ready.",
}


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


def _derive_recovery(error_code: str, status_code: int) -> str:
    if error_code in _RECOVERY_SUGGESTIONS:
        return _RECOVERY_SUGGESTIONS[error_code]
    if status_code == 401:
        return _RECOVERY_SUGGESTIONS["AUTH_REQUIRED"]
    if status_code == 403:
        return "Verify workspace ownership or administrator role permissions."
    if status_code == 404:
        return "Verify the requested resource identifier or endpoint path."
    if status_code == 422 or status_code == 400:
        return "Review request payload fields, file formats, and parameter bounds before retrying."
    return "Inspect server logs with the attached Trace ID or contact the system administrator."


def _error_payload(request: Request, status_code: int, error_code: str, detail: object) -> dict:
    req_id = getattr(request.state, "request_id", None)
    request.state.error_code = error_code
    user_msg = (
        str(detail)
        if isinstance(detail, str) and status_code < 500
        else ("Validation failed on the submitted request fields." if status_code == 422 else "The server encountered an unexpected issue while processing this request.")
    )
    return {
        "detail": detail,
        "error_code": error_code,
        "status_code": status_code,
        "path": str(request.url.path),
        "request_id": req_id,
        "trace_id": req_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "user_message": user_msg,
        "developer_details": f"{error_code} ({status_code}) on {request.method} {request.url.path}: {detail}",
        "recovery_suggestion": _derive_recovery(error_code, status_code),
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
        code = "BAD_REQUEST" if exc.status_code == 400 else ("AUTH_REQUIRED" if exc.status_code == 401 else "HTTP_ERROR")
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
