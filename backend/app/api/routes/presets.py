"""Held-out real clinical preset loader endpoints."""

from fastapi import APIRouter, Depends

from ...schemas import PresetCaseResponse
from ...services.inference_service import CDSSInferenceService
from ..deps import get_cdss_service

router = APIRouter(tags=["Clinical Presets"])


@router.get("/presets/{preset_id}", response_model=PresetCaseResponse)
def get_preset(
    preset_id: str,
    service: CDSSInferenceService = Depends(get_cdss_service),
) -> PresetCaseResponse:
    """Load real held-out local test-split modality inputs for interactive CDSS evaluation."""
    return service.get_real_preset(preset_id)
