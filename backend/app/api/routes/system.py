"""System health, database connectivity & runtime metadata endpoints."""

import sqlite3

from fastapi import APIRouter, Depends

from ...database.session import get_db
from ...schemas import HealthResponse
from ...services.inference_service import CDSSInferenceService
from ..deps import get_cdss_service

router = APIRouter(tags=["System"])


@router.get("/health", response_model=HealthResponse)
def health(
    service: CDSSInferenceService = Depends(get_cdss_service),
    db: sqlite3.Connection = Depends(get_db),
) -> HealthResponse:
    """Return active model identity, device, parameter counts, and live database connectivity."""
    db_status = "connected"
    try:
        db.execute("SELECT 1").fetchone()
    except Exception:
        db_status = "error"
    res = service.get_health()
    return res.model_copy(update={"database_status": db_status})
