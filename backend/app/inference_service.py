"""Backward-compatible re-export shim for CDSSInferenceService."""

from .services.inference_service import CDSSInferenceService, CLINICAL_DISCLAIMER, MODALITY_META

__all__ = ["CDSSInferenceService", "CLINICAL_DISCLAIMER", "MODALITY_META"]
