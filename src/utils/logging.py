"""Centralized rotating logging setup for BreastCancer-Multimodal-AI."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Dict, Optional, Union

from src.utils.paths import resolve_project_path


def setup_logging(
    name: str = "BreastCancer-Multimodal-AI",
    log_dir: Optional[Union[str, Path]] = None,
    log_filename: str = "framework.log",
    level: Union[int, str] = logging.INFO,
    max_bytes: int = 10 * 1024 * 1024,
    backup_count: int = 5,
    console: bool = True,
) -> logging.Logger:
    """Configure a structured logger with rotating file and optional console handlers.

    Args:
        name: Logger identifier.
        log_dir: Directory for rotating log files (defaults to outputs/logs).
        log_filename: Output log file name.
        level: Logging level name or integer.
        max_bytes: Maximum size per log file before rotation.
        backup_count: Number of rotated backups to retain.
        console: Whether to attach a StreamHandler.

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)
    numeric_level = (
        getattr(logging, str(level).upper(), logging.INFO)
        if isinstance(level, str)
        else level
    )
    logger.setLevel(numeric_level)
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    target_dir = resolve_project_path(log_dir or "outputs/logs")
    target_dir.mkdir(parents=True, exist_ok=True)
    log_path = target_dir / log_filename

    file_handler = RotatingFileHandler(
        filename=log_path,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(numeric_level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    if console:
        stream_handler = logging.StreamHandler()
        stream_handler.setLevel(numeric_level)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    return logger


def setup_logging_from_config(config: Dict[str, Any], name: str = "BreastCancer-Multimodal-AI") -> logging.Logger:
    """Initialize logger using values from loaded YAML configuration."""
    log_cfg = config.get("logging", {})
    paths_cfg = config.get("paths", {})
    return setup_logging(
        name=name,
        log_dir=paths_cfg.get("logs_dir", "outputs/logs"),
        log_filename=log_cfg.get("log_filename", "framework.log"),
        level=log_cfg.get("level", "INFO"),
        max_bytes=int(log_cfg.get("max_bytes", 10 * 1024 * 1024)),
        backup_count=int(log_cfg.get("backup_count", 5)),
        console=bool(log_cfg.get("console", True)),
    )
