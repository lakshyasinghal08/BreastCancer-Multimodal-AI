"""Isolated Demo Service Layer delegating cleanly to backend.app.demo modules.

Strictly separated from persisted database tables (users, patients, clinical_cases,
diagnostic_reports). Reuses CDSSInferenceService.predict end-to-end with zero fabricated values.
"""

from __future__ import annotations

from typing import Optional

from ..demo import ALL_MODALITY_KEYS, DEMO_SAFETY_LABEL, DemoLoader, DemoRepository
from ..schemas import (
    DemoCasePayloadResponse,
    DemoCasesListResponse,
    DemoExplainabilityResponse,
    DemoReportResponse,
    DemoRunResponse,
)
from .inference_service import CDSSInferenceService

__all__ = ["ALL_MODALITY_KEYS", "DEMO_SAFETY_LABEL", "DemoService"]


class DemoService:
    """Orchestrates read-only synthetic demo catalog loading, live runs, reports & XAI."""

    def __init__(self, inference_service: CDSSInferenceService) -> None:
        self._inference_service = inference_service
        self._repository = DemoRepository()
        self._loader = DemoLoader(inference_service=inference_service, repository=self._repository)

    def list_demo_cases(
        self,
        *,
        search: Optional[str] = None,
        task_type: Optional[str] = None,
        difficulty: Optional[str] = None,
    ) -> DemoCasesListResponse:
        """Return controlled synthetic demo patients with optional search/filter parameters."""
        return self._repository.list_cases(search=search, task_type=task_type, difficulty=difficulty)

    def load_demo_case(self, demo_case_id: str) -> DemoCasePayloadResponse:
        """Load synthetic metadata alongside exact real held-out modality inputs."""
        return self._loader.load_case_payload(demo_case_id)

    def run_demo_case(self, demo_case_id: str) -> DemoRunResponse:
        """Execute live PyTorch multimodal prediction pipeline for a sample case."""
        return self._loader.run_demo_case(demo_case_id)

    def get_demo_report(self, demo_case_id: str) -> DemoReportResponse:
        """Return transient calibrated diagnostic report computed by live inference."""
        return self._loader.get_demo_report(demo_case_id)

    def get_demo_explainability(self, demo_case_id: str) -> DemoExplainabilityResponse:
        """Return transient multi-level explainability bundle (Attention, Grad-CAM, SHAP)."""
        return self._loader.get_demo_explainability(demo_case_id)
