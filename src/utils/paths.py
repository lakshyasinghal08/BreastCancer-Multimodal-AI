"""Centralized, portable path & environment resolution utilities across OS and containers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Union

from .exceptions import DatasetError

PathLike = Union[str, Path]


def _is_repo_root(candidate: Path) -> bool:
    """Return True if candidate directory looks like the MammoSense repository root."""
    return (candidate / "pyproject.toml").is_file() or (
        (candidate / "src").is_dir() and (candidate / "configs").is_dir()
    )


def get_project_root() -> Path:
    """Resolve repository root cleanly across Local, VSCode, Windows, Linux, Render, Docker, and CI.

    Resolution order:
    1. Explicit environment override (``BCA_BASE_DIR`` or ``MAMMOSENSE_ROOT_DIR``).
    2. Package-relative ancestor (``<repo>/src/utils/paths.py`` -> ``parents[2]``) when editable/repo-local.
    3. Current working directory and its ancestors containing ``pyproject.toml`` / ``src`` + ``configs``.
    """
    for env_var in ("BCA_BASE_DIR", "MAMMOSENSE_ROOT_DIR"):
        env_root = os.environ.get(env_var)
        if env_root and env_root.strip():
            root = Path(env_root.strip()).expanduser().resolve()
            if root.exists():
                return root

    pkg_root = Path(__file__).resolve().parents[2]
    if _is_repo_root(pkg_root):
        return pkg_root

    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents):
        if _is_repo_root(candidate):
            return candidate

    return pkg_root


def get_environment_mode() -> str:
    """Auto-detect runtime environment mode: ``testing`` | ``development`` | ``production``."""
    explicit = os.environ.get("MAMMOSENSE_ENV", "").strip().lower()
    if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("MAMMOSENSE_TESTING") == "1":
        return "testing"
    if explicit in {"development", "dev", "local"}:
        return "development"
    if explicit in {"testing", "test"}:
        return "testing"
    if explicit in {"production", "prod"}:
        return "production"
    if os.environ.get("RENDER") or os.environ.get("VERCEL") or os.environ.get("PORT"):
        return "production"
    return "development"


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

    search_candidates = (
        [candidate]
        if candidate.is_absolute()
        else [root / candidate, root / "datasets" / candidate]
    )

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
