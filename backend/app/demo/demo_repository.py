"""Read-only repository exposing curated synthetic demo patients & search/filter queries."""

from __future__ import annotations

from typing import List, Optional

from ..core.exceptions import ResourceNotFoundError
from ..schemas import DemoCaseListItem, DemoCasesListResponse
from .demo_cases import DemoSpec, get_demo_catalog, resolve_demo_spec
from .sample_data import ALL_MODALITY_KEYS, DEMO_SAFETY_LABEL


class DemoRepository:
    """Read-only in-memory repository for public sample clinical cases (never writes to SQLite)."""

    def get_spec(self, demo_case_id: str) -> DemoSpec:
        spec = resolve_demo_spec(demo_case_id)
        if spec is None:
            raise ResourceNotFoundError(
                f"Unknown demo_case_id: {demo_case_id!r}",
                error_code="DEMO_CASE_NOT_FOUND",
            )
        return spec

    @staticmethod
    def to_list_item(spec: DemoSpec) -> DemoCaseListItem:
        missing = [m for m in ALL_MODALITY_KEYS if m not in spec.available_modalities]
        return DemoCaseListItem(
            demo_case_id=spec.demo_case_id,
            patient_tag=spec.patient_tag,
            title=spec.title,
            subtitle=spec.subtitle,
            description=spec.description,
            task_type=spec.task_type,
            prediction_type=spec.prediction_type,
            difficulty=spec.difficulty,
            clinical_summary=spec.clinical_summary,
            expected_prediction_hint=spec.expected_prediction_hint,
            expected_confidence_hint=spec.expected_confidence_hint,
            is_read_only=True,
            patient=spec.patient,
            available_modalities=list(spec.available_modalities),
            missing_modalities=missing,
            expected_highlights=spec.expected_highlights,
            research_capability=spec.research_capability,
            safety_label=DEMO_SAFETY_LABEL,
        )

    def list_cases(
        self,
        *,
        search: Optional[str] = None,
        task_type: Optional[str] = None,
        difficulty: Optional[str] = None,
    ) -> DemoCasesListResponse:
        q = search.strip().lower() if search and search.strip() else None
        task_q = task_type.strip().lower() if task_type and task_type.strip() else None
        diff_q = difficulty.strip().lower() if difficulty and difficulty.strip() else None

        items: List[DemoCaseListItem] = []
        for spec in get_demo_catalog():
            if task_q and spec.task_type.lower() != task_q:
                continue
            if diff_q and spec.difficulty.lower() != diff_q:
                continue
            if q:
                haystack = " ".join(
                    [
                        spec.demo_case_id,
                        spec.patient_tag,
                        spec.title,
                        spec.subtitle,
                        spec.description,
                        spec.prediction_type,
                        spec.difficulty,
                        spec.research_capability,
                        spec.patient.demo_patient_id,
                        spec.patient.display_name,
                        spec.patient.clinical_profile,
                        spec.patient.clinical_notes,
                        *spec.available_modalities,
                    ]
                ).lower()
                if q not in haystack:
                    continue
            items.append(self.to_list_item(spec))

        return DemoCasesListResponse(
            safety_banner=DEMO_SAFETY_LABEL,
            total_cases=len(items),
            cases=items,
        )
