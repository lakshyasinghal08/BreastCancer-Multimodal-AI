"""Research Validation Dashboard & Anonymized Dataset Explorer endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from ...schemas.research import (
    DatasetExplorerResponse,
    MissingModalityResponse,
    ResearchAblationResponse,
    ResearchComparisonResponse,
    ResearchMetricsResponse,
)
from ...services.research_service import ResearchService, get_research_service

router = APIRouter(prefix="/research", tags=["Research Validation"])


@router.get("/metrics", response_model=ResearchMetricsResponse)
def get_research_metrics(
    threshold: float = Query(default=0.5, ge=0.05, le=0.95),
    service: ResearchService = Depends(get_research_service),
) -> ResearchMetricsResponse:
    """Serve verified model metrics, ROC/PR curves, thresholded confusion matrices, calibration, and XAI validation."""
    return service.get_metrics(threshold=threshold)


@router.get("/comparison", response_model=ResearchComparisonResponse)
def get_research_comparison(
    service: ResearchService = Depends(get_research_service),
) -> ResearchComparisonResponse:
    """Serve verified unimodal, multimodal, and detached efficiency benchmarks."""
    return service.get_comparison()


@router.get("/ablation", response_model=ResearchAblationResponse)
def get_research_ablation(
    service: ResearchService = Depends(get_research_service),
) -> ResearchAblationResponse:
    """Serve RNA PCA-16, fusion architecture, XAI faithfulness, calibration, and ultrasound noise ablations."""
    return service.get_ablation()


@router.get("/missing-modality", response_model=MissingModalityResponse)
def get_missing_modality_analysis(
    service: ResearchService = Depends(get_research_service),
) -> MissingModalityResponse:
    """Serve single-drop and multi-missing modality resilience sweeps across TCGA out-of-fold predictions."""
    return service.get_missing_modality()


@router.get("/dataset", response_model=DatasetExplorerResponse)
def get_dataset_explorer(
    service: ResearchService = Depends(get_research_service),
) -> DatasetExplorerResponse:
    """Serve anonymized dataset breakdown, split leakage audit, and modality cardinality counts (zero PHI)."""
    return service.get_dataset_explorer()
