"""Centralized request validation and numeric sanitization utilities."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image

from ..core.exceptions import PayloadValidationError

ALLOWED_IMAGE_EXTENSIONS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
ALLOWED_TASK_TYPES: Tuple[str, ...] = ("diagnosis", "t_stage", "survival")


def sanitize_value(v: Any) -> Any:
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    if pd.isna(v):
        return None
    return v


def sanitize_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        records.append({str(k): sanitize_value(v) for k, v in row.items()})
    return records


def opt_float(val: Any) -> Optional[float]:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    return None if (math.isnan(f) or math.isinf(f)) else f


def opt_int(val: Any) -> Optional[int]:
    f = opt_float(val)
    return int(round(f)) if f is not None else None


def validate_task_type(task_type: str, allowed: Tuple[str, ...] = ALLOWED_TASK_TYPES) -> str:
    t_clean = str(task_type or "").lower().strip()
    if t_clean not in allowed:
        raise PayloadValidationError(
            f"Invalid task_type {task_type!r}. Expected one of {', '.join(allowed)}.",
            status_code=422,
            error_code="INVALID_TASK_TYPE",
        )
    return t_clean


def validate_image_upload(
    modality_key: str,
    filename: str,
    raw_bytes: bytes,
    max_bytes: int = 26_214_400,
    allowed_extensions: Tuple[str, ...] = ALLOWED_IMAGE_EXTENSIONS,
) -> Path:
    """Validate uploaded medical image byte size, extension, and PIL image header integrity."""
    if not raw_bytes:
        raise PayloadValidationError(f"Empty image upload received for {modality_key}.", status_code=422)
    if len(raw_bytes) > max_bytes:
        raise PayloadValidationError(
            f"Image upload for {modality_key} exceeds maximum size limit ({max_bytes // (1024 * 1024)} MB).",
            status_code=422,
            error_code="IMAGE_TOO_LARGE",
        )
    ext = Path(filename or "upload.png").suffix.lower() or ".png"
    if ext not in allowed_extensions:
        raise PayloadValidationError(
            f"Unsupported image extension {ext!r} for {modality_key}. Allowed: {', '.join(allowed_extensions)}.",
            status_code=422,
            error_code="UNSUPPORTED_IMAGE_FORMAT",
        )
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.verify()
    except Exception as exc:
        raise PayloadValidationError(
            f"Invalid or unreadable image file for {modality_key}: {exc}",
            status_code=422,
            error_code="CORRUPT_IMAGE",
        ) from exc
    return Path(filename or f"{modality_key}{ext}")


def parse_and_validate_tabular_payload(raw_text: str, max_bytes: int = 2_097_152) -> pd.DataFrame:
    """Parse JSON or single-row CSV tabular input with strict non-empty validation."""
    if len(raw_text.encode("utf-8", errors="ignore")) > max_bytes:
        raise PayloadValidationError(
            f"Tabular payload exceeds maximum allowed size ({max_bytes // 1024} KB).",
            status_code=422,
            error_code="TABULAR_TOO_LARGE",
        )
    text = raw_text.strip().lstrip("\ufeff")
    if not text:
        raise PayloadValidationError("Empty tabular payload provided.", status_code=422)
    if text.startswith("{") or text.startswith("["):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise PayloadValidationError(f"Malformed JSON in tabular payload: {exc.msg}", status_code=422) from exc
        if isinstance(parsed, dict):
            if not parsed:
                raise PayloadValidationError("Empty JSON object provided for tabular payload.", status_code=422)
            df = pd.DataFrame([parsed])
        elif isinstance(parsed, list):
            if len(parsed) == 0:
                raise PayloadValidationError("Empty JSON array provided for tabular payload.", status_code=422)
            df = pd.DataFrame([parsed[0]]) if isinstance(parsed[0], dict) else pd.DataFrame([parsed])
        else:
            raise PayloadValidationError("Unsupported JSON payload for tabular modality.", status_code=422)
    else:
        try:
            df = pd.read_csv(io.StringIO(text)).iloc[:1].copy()
        except Exception as exc:
            raise PayloadValidationError(f"Failed to parse CSV tabular payload: {exc}", status_code=422) from exc

    if len(df) == 0:
        raise PayloadValidationError("Tabular payload contains headers with zero patient data rows.", status_code=422)
    df.columns = pd.Index([str(c).strip().lstrip("\ufeff") for c in df.columns])
    return df


def sanitize_text_input(raw: Optional[str], max_length: int = 1000) -> Optional[str]:
    """Strip dangerous control bytes and neutralize basic script/HTML angle brackets safely."""
    if raw is None:
        return None
    cleaned = "".join(ch for ch in str(raw) if ch in ("\n", "\t") or ord(ch) >= 32)
    cleaned = cleaned.replace("<script", "&lt;script").replace("</script>", "&lt;/script&gt;").strip()
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length]
    return cleaned or None


def safe_resolve_under_root(root_dir: Path, relative_or_name: str) -> Path:
    """Resolve user-supplied subpath strictly inside root_dir, blocking path traversal ('..')."""
    base = Path(root_dir).resolve()
    candidate = (base / str(relative_or_name).strip()).resolve()
    try:
        candidate.relative_to(base)
    except ValueError as exc:
        raise PayloadValidationError(
            "Invalid path parameter: directory traversal is not permitted.",
            status_code=422,
            error_code="PATH_TRAVERSAL_BLOCKED",
        ) from exc
    return candidate
