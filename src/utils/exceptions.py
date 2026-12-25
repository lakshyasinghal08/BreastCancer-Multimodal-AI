"""Custom exception hierarchy for BreastCancer-Multimodal-AI."""

from __future__ import annotations


class BreastCancerAIError(Exception):
    """Base exception for all framework errors."""


class ConfigurationError(BreastCancerAIError):
    """Raised when configuration loading or validation fails."""


class DatasetError(BreastCancerAIError):
    """Raised when dataset discovery, splitting, or loading fails."""


class ValidationError(BreastCancerAIError):
    """Raised when input or schema validation fails."""


class CheckpointError(BreastCancerAIError):
    """Raised when checkpoint loading, saving, or checksum verification fails."""


class ModelLoadError(BreastCancerAIError):
    """Raised when model instantiation or weight restoration fails."""


class DeploymentError(BreastCancerAIError):
    """Raised when deployment runtime or inference execution fails."""
