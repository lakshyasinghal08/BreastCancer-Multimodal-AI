"""Advanced Explainable AI, Counterfactual & What-If Simulation REST endpoints."""

from __future__ import annotations

import sqlite3
from typing import Optional

from fastapi import APIRouter, Depends

from ...auth import get_optional_current_user
from ...database.models import User
from ...database.session import get_db
from ...schemas.counterfactual import (
    CounterfactualResponse,
    ModalityImpactResponse,
    SimulationRequest,
    SimulationResponse,
)
from ...services.counterfactual_service import CounterfactualService
from ...services.inference_service import CDSSInferenceService
from ..deps import get_cdss_service

router = APIRouter(prefix="/explainability", tags=["Advanced Explainable AI"])


def _get_cf_service(service: CDSSInferenceService = Depends(get_cdss_service)) -> CounterfactualService:
    return CounterfactualService(service)


@router.get("/counterfactual/{report_id}", response_model=CounterfactualResponse)
def get_counterfactual_explanation(
    report_id: str,
    cf_service: CounterfactualService = Depends(_get_cf_service),
    current_user: Optional[User] = Depends(get_optional_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> CounterfactualResponse:
    """Compute genuine counterfactual perturbation sensitivity via live PyTorch model evaluation."""
    return cf_service.generate_counterfactual(
        report_id=report_id,
        current_user=current_user,
        db=db,
    )


@router.post("/simulation/{report_id}", response_model=SimulationResponse)
def simulate_what_if(
    report_id: str,
    payload: SimulationRequest,
    cf_service: CounterfactualService = Depends(_get_cf_service),
    current_user: Optional[User] = Depends(get_optional_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> SimulationResponse:
    """Simulate removing modalities or modifying tabular features using the real inference pipeline."""
    return cf_service.run_simulation(
        report_id=report_id,
        request=payload,
        current_user=current_user,
        db=db,
    )


@router.get("/modality-impact/{report_id}", response_model=ModalityImpactResponse)
def get_modality_impact(
    report_id: str,
    cf_service: CounterfactualService = Depends(_get_cf_service),
    current_user: Optional[User] = Depends(get_optional_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> ModalityImpactResponse:
    """Inspect gated modality attention weights, leave-one-out sensitivity & SHAP feature drivers."""
    return cf_service.get_modality_impact(
        report_id=report_id,
        current_user=current_user,
        db=db,
    )
