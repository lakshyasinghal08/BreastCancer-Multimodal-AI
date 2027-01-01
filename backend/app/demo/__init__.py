"""Official isolated Sample Data & Demo Architecture for MammoSense."""

from .demo_cases import DemoSpec, get_demo_catalog, resolve_demo_spec
from .demo_loader import DemoLoader
from .demo_repository import DemoRepository
from .sample_data import ALL_MODALITY_KEYS, DEMO_SAFETY_LABEL, FLAGSHIP_RESEARCH_DEMO_ID

__all__ = [
    "ALL_MODALITY_KEYS",
    "DEMO_SAFETY_LABEL",
    "FLAGSHIP_RESEARCH_DEMO_ID",
    "DemoSpec",
    "DemoRepository",
    "DemoLoader",
    "get_demo_catalog",
    "resolve_demo_spec",
]
