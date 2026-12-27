"""Model registry & verified research benchmark endpoints."""

from fastapi import APIRouter, Depends

from ...schemas import BenchmarksResponse, ModelsResponse
from ...services.inference_service import CDSSInferenceService
from ..deps import get_cdss_service

router = APIRouter(tags=["Registry & Benchmarks"])


@router.get("/models", response_model=ModelsResponse)
def list_models(service: CDSSInferenceService = Depends(get_cdss_service)) -> ModelsResponse:
    """List verified multimodal, dual-modal, and unimodal checkpoints with disk sizes & metrics."""
    return service.get_models()


@router.get("/benchmarks", response_model=BenchmarksResponse)
def get_benchmarks(service: CDSSInferenceService = Depends(get_cdss_service)) -> BenchmarksResponse:
    """Serve verified evaluation CSV tables as cleanly typed JSON."""
    return service.get_benchmarks()
