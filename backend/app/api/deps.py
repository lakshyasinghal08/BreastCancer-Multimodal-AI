"""FastAPI dependency providers for MammoSense services."""

from __future__ import annotations

from typing import Optional

from ..services.inference_service import CDSSInferenceService

_service: Optional[CDSSInferenceService] = None


def get_cdss_service() -> CDSSInferenceService:
    """Return the singleton CDSSInferenceService instance."""
    global _service
    if _service is None:
        _service = CDSSInferenceService()
    return _service
