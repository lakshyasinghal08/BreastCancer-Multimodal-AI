"""System health & runtime metadata endpoints."""

from fastapi import APIRouter, Depends

from ...schemas import HealthResponse
from ...services.inference_service import CDSSInferenceService
from ..deps import get_cdss_service

router = APIRouter(tags=["System"])


@router.get("/health", response_model=HealthResponse)
def health(service: CDSSInferenceService = Depends(get_cdss_service)) -> HealthResponse:
    """Return active model identity, device, parameter counts, and checkpoint timestamp."""
    return service.get_health()
