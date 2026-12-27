"""Structured application logging setup for the MammoSense CDSS backend."""

from __future__ import annotations

import logging
import sys


def setup_logging(level: str = "INFO") -> logging.Logger:
    """Configure consistent console logging for MammoSense backend components."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger = logging.getLogger("mammosense")
    logger.setLevel(numeric_level)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%SZ",
            )
        )
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def get_logger(name: str = "mammosense.backend") -> logging.Logger:
    """Return a child logger inheriting MammoSense formatting."""
    setup_logging()
    return logging.getLogger(name)
