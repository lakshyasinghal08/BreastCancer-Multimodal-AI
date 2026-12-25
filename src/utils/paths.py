"""Portable path resolution utilities without hardcoded drive letters."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

from src.utils.exceptions import DatasetError

PathLike = Union[str, Path]


def get_project_root() -> Path:
    """Resolve the repository root dynamically or via BCA_BASE_DIR.

    Returns:
        Absolute Path pointing to the repository root directory.
    """
    env_root = os.environ.get("BCA_BASE_DIR")
    if env_root:
        root = Path(env_root).expanduser().resolve()
        if root.exists():
            return root
    return Path(__file__).resolve().parents[2]


def resolve_project_path(path: PathLike, base_dir: Optional[PathLike] = None) -> Path:
    """Resolve a relative or absolute path against the project root.

    Args:
        path: Input path string or Path object.
        base_dir: Optional explicit project root override.

    Returns:
        Resolved Path object.
    """
    root = Path(base_dir).resolve() if base_dir is not None else get_project_root()
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return (root / candidate).resolve()


def resolve_dataset_path(
    rel_or_abs_path: PathLike,
    base_dir: Optional[PathLike] = None,
    must_exist: bool = False,
) -> Optional[Path]:
    """Resolve a dataset file path safely across Windows, Linux, WSL, and containers.

    Args:
        rel_or_abs_path: Path stored in a manifest (relative to root or datasets/).
        base_dir: Optional repository root override.
        must_exist: If True, raise DatasetError when no candidate exists.

    Returns:
        Resolved existing Path, or None if not found and must_exist is False.
    """
    if not rel_or_abs_path or str(rel_or_abs_path).strip().lower() in {"", "none", "nan"}:
        if must_exist:
            raise DatasetError(f"Empty or invalid dataset path: {rel_or_abs_path!r}")
        return None

    root = Path(base_dir).resolve() if base_dir is not None else get_project_root()
    raw = str(rel_or_abs_path).replace("\\", "/")
    candidate = Path(raw)

    search_candidates = [candidate] if candidate.is_absolute() else [root / candidate, root / "datasets" / candidate]

    # Support stripping legacy hardcoded drive prefixes (e.g. D:/BreastCancer-Multimodal-AI/datasets/...)
    if "datasets/" in raw:
        tail = raw.split("datasets/", maxsplit=1)[1]
        search_candidates.append(root / "datasets" / tail)

    for item in search_candidates:
        if item.exists():
            return item.resolve()

    if must_exist:
        raise DatasetError(f"Dataset file not found for path specification: {rel_or_abs_path!r}")
    return None


def ensure_dir(path: PathLike) -> Path:
    """Create a directory and parent folders if missing."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory
