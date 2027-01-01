"""Canonical metadata constants and curated synthetic demo cohort definitions (Patients A-J)."""

from __future__ import annotations

from typing import Tuple

DEMO_SAFETY_LABEL = "Synthetic Demo Data - Not For Clinical Use"
FLAGSHIP_RESEARCH_DEMO_ID = "demo_multimodality_rescue"

ALL_MODALITY_KEYS: Tuple[str, ...] = (
    "mammography",
    "ultrasound",
    "histopathology",
    "mri",
    "clinical",
    "ehr",
    "rna_cnv",
)
