"""FastAPI application package for MammoSense CDSS."""

from .core.startup import ensure_ephemeral_runtime_dirs

ensure_ephemeral_runtime_dirs()
