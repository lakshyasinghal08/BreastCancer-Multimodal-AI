"""Backward-compatible re-export shim for CDSSInferenceService."""

from .services.inference_service import CLINICAL_DISCLAIMER, MODALITY_META, CDSSInferenceService

__all__ = ["CDSSInferenceService", "CLINICAL_DISCLAIMER", "MODALITY_META"]
