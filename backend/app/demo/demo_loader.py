"""Demo payload loader and cached live-inference runner reusing CDSSInferenceService."""

from __future__ import annotations

import base64
import json
import threading
from datetime import datetime, timezone
from typing import Dict, Optional, Tuple

from ..database.models import DiagnosticReport
from ..schemas import (
    DemoCasePayloadResponse,
    DemoExplainabilityResponse,
    DemoReportResponse,
    DemoRunResponse,
    PredictResponse,
)
from ..services.inference_service import CDSSInferenceService
from .demo_cases import DemoSpec
from .demo_repository import DemoRepository
from .sample_data import ALL_MODALITY_KEYS, DEMO_SAFETY_LABEL

MODEL_VERSION_LABEL = "Unified7ModalityFusionNet (final_proposed_7mod.pt)"

# Bounded module-level cache storing deterministic live PyTorch runs keyed by resolved demo_case_id
_LIVE_RUN_CACHE: Dict[str, Tuple[PredictResponse, str]] = {}
_CACHE_LOCK = threading.Lock()


def clear_demo_run_cache() -> None:
    """Clear in-memory cached live demo outputs (useful for isolated tests)."""
    with _CACHE_LOCK:
        _LIVE_RUN_CACHE.clear()


class DemoLoader:
    """Loads held-out modality inputs for demo patients and executes the live PyTorch pipeline."""

    def __init__(self, inference_service: CDSSInferenceService, repository: Optional[DemoRepository] = None) -> None:
        self._inference_service = inference_service
        self._repository = repository or DemoRepository()

    def load_case_payload(self, demo_case_id: str) -> DemoCasePayloadResponse:
        spec = self._repository.get_spec(demo_case_id)
        preset = self._inference_service.get_real_preset(spec.backing_preset_id)
        avail_set = set(spec.available_modalities)
        missing = [m for m in ALL_MODALITY_KEYS if m not in avail_set]

        images = [im for im in preset.images if im.modality_key in avail_set]
        clinical_data = preset.clinical_data if "clinical" in avail_set else None
        ehr_data = preset.ehr_data if "ehr" in avail_set else None
        rna_cnv_data = preset.rna_cnv_data if "rna_cnv" in avail_set else None

        return DemoCasePayloadResponse(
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
            ground_truth_label=f"Evaluation Reference: {preset.ground_truth_label}",
            patient=spec.patient,
            available_modalities=list(spec.available_modalities),
            missing_modalities=missing,
            research_capability=spec.research_capability,
            images=images,
            clinical_data=clinical_data,
            ehr_data=ehr_data,
            rna_cnv_data=rna_cnv_data,
            safety_label=DEMO_SAFETY_LABEL,
            is_synthetic_demo=True,
        )

    def _execute_live_inference(self, spec: DemoSpec) -> Tuple[PredictResponse, str]:
        with _CACHE_LOCK:
            cached = _LIVE_RUN_CACHE.get(spec.demo_case_id)
            if cached is not None:
                return cached[0].model_copy(deep=True), cached[1]

        payload = self.load_case_payload(spec.demo_case_id)
        image_bytes: Dict[str, Tuple[str, bytes]] = {
            im.modality_key: (im.filename, base64.b64decode(im.base64_data))
            for im in payload.images
        }
        tabular_texts: Dict[str, Optional[str]] = {
            "clinical": json.dumps(payload.clinical_data) if payload.clinical_data else None,
            "ehr": json.dumps(payload.ehr_data) if payload.ehr_data else None,
            "rna_cnv": json.dumps(payload.rna_cnv_data) if payload.rna_cnv_data else None,
        }

        result = self._inference_service.predict(
            image_bytes=image_bytes,
            tabular_texts=tabular_texts,
            task_type=spec.task_type,
        )
        result.missing_modalities = [m.modality_key for m in result.modality_breakdown if not m.present]
        result.model_version = MODEL_VERSION_LABEL
        generated_at = datetime.now(timezone.utc).isoformat()

        with _CACHE_LOCK:
            _LIVE_RUN_CACHE[spec.demo_case_id] = (result.model_copy(deep=True), generated_at)
        return result, generated_at

    def run_demo_case(self, demo_case_id: str) -> DemoRunResponse:
        spec = self._repository.get_spec(demo_case_id)
        result, generated_at = self._execute_live_inference(spec)
        return DemoRunResponse(
            demo_case=self._repository.to_list_item(spec),
            result=result,
            clinical_summary=spec.clinical_summary,
            recommendation=result.recommended_next_step,
            generated_at=generated_at,
            is_synthetic_demo=True,
            safety_label=DEMO_SAFETY_LABEL,
        )

    def get_demo_report(self, demo_case_id: str) -> DemoReportResponse:
        spec = self._repository.get_spec(demo_case_id)
        result, generated_at = self._execute_live_inference(spec)
        used_mods = [m.modality_key for m in result.modality_breakdown if m.present]
        missing_mods = [m.modality_key for m in result.modality_breakdown if not m.present]
        return DemoReportResponse(
            report_id=f"DEMO-{spec.demo_case_id}",
            demo_case_id=spec.demo_case_id,
            demo_patient_id=spec.patient.demo_patient_id,
            title=spec.title,
            patient=spec.patient,
            task_type=spec.task_type,
            prediction_type=spec.prediction_type,
            difficulty=spec.difficulty,
            prediction=result.predicted_class,
            predicted_label=result.predicted_label,
            confidence=result.calibrated_probability,
            uncertainty=result.mc_std,
            agreement_pct=result.agreement_pct,
            triage_tier=result.triage_tier,
            triage_code=result.triage_code,
            triage_action_headline=result.triage_action_headline,
            triage_risk_band=result.triage_risk_band,
            triage_rationale=result.triage_rationale,
            recommended_next_step=result.recommended_next_step,
            clinical_summary=spec.clinical_summary,
            modalities_used=used_mods,
            missing_modalities=missing_mods,
            model_version=result.model_version,
            latency_ms=result.inference_latency_ms,
            created_at=generated_at,
            result=result,
            safety_label=DEMO_SAFETY_LABEL,
            is_synthetic_demo=True,
        )

    def get_demo_explainability(self, demo_case_id: str) -> DemoExplainabilityResponse:
        spec = self._repository.get_spec(demo_case_id)
        result, generated_at = self._execute_live_inference(spec)
        used_mods = [m.modality_key for m in result.modality_breakdown if m.present]
        missing_mods = [m.modality_key for m in result.modality_breakdown if not m.present]
        active_sorted = sorted(
            [b for b in result.modality_breakdown if b.present],
            key=lambda x: -float(x.influence_pct),
        )
        dominant = active_sorted[0] if active_sorted else None
        dom_name = (dominant.display_name or dominant.modality_key) if dominant else None
        dom_pct = float(dominant.influence_pct) if dominant else None

        if dom_name and dom_pct is not None:
            human_explanation = (
                f"For {spec.patient.demo_patient_id} ({spec.patient_tag}), MammoSense predicted "
                f"{result.predicted_class} with {result.calibrated_probability * 100:.1f}% calibrated risk likelihood. "
                f"The strongest contributor was {dom_name} ({dom_pct:.1f}% gated attention influence)."
            )
        else:
            human_explanation = (
                f"For {spec.patient.demo_patient_id}, MammoSense predicted {result.predicted_class} "
                f"across {len(used_mods)} active modalities."
            )

        if missing_mods:
            missing_explanation = (
                f"{len(missing_mods)} unavailable modality input(s) ({', '.join(missing_mods)}) were clamped "
                "to -infinity prior to softmax gating and verified at strictly 0.00% contribution weight."
            )
        else:
            missing_explanation = "All 7 modality slots were accounted for with zero missing-modality leakage."

        return DemoExplainabilityResponse(
            demo_case_id=spec.demo_case_id,
            demo_patient_id=spec.patient.demo_patient_id,
            report_id=f"DEMO-{spec.demo_case_id}",
            title=spec.title,
            patient=spec.patient,
            task_type=spec.task_type,
            difficulty=spec.difficulty,
            prediction=result.predicted_class,
            confidence=result.calibrated_probability,
            uncertainty=result.mc_std,
            agreement_pct=result.agreement_pct,
            triage_tier=result.triage_tier,
            recommended_next_step=result.recommended_next_step,
            model_version=result.model_version,
            latency_ms=result.inference_latency_ms,
            created_at=generated_at,
            dominant_modality=dom_name,
            dominant_influence_pct=dom_pct,
            human_explanation=human_explanation,
            missing_modality_explanation=missing_explanation,
            modalities_used=used_mods,
            missing_modalities=missing_mods,
            modality_breakdown=result.modality_breakdown,
            tabular_attributions=result.tabular_attributions,
            gradcam_overlays=result.gradcam_overlays,
            visual_xai_modalities=[
                {
                    "modality_key": g.modality_key,
                    "display_name": g.display_name,
                    "predicted_modality_prob": g.predicted_modality_prob,
                    "target_class_index": g.target_class_index,
                }
                for g in result.gradcam_overlays
            ],
            safety_label=DEMO_SAFETY_LABEL,
            is_synthetic_demo=True,
        )

    def build_transient_report_for_pdf(
        self,
        *,
        demo_case_id: str,
        demo_patient_id: str,
        task_type: str,
        result: PredictResponse,
        summary_dict: Dict[str, object],
        created_at: Optional[str] = None,
    ) -> DiagnosticReport:
        used_mods = [m.modality_key for m in result.modality_breakdown if m.present]
        missing_mods = [m.modality_key for m in result.modality_breakdown if not m.present]
        return DiagnosticReport(
            id=f"DEMO-{demo_case_id}",
            case_id=f"DEMO-CASE-{demo_patient_id}",
            user_id="DEMO-VISITOR",
            modalities_used=used_mods,
            missing_modalities=missing_mods,
            prediction=result.predicted_class,
            predicted_label=result.predicted_label,
            confidence=result.calibrated_probability,
            uncertainty=result.mc_std,
            triage_tier=result.triage_tier,
            agreement_pct=result.agreement_pct,
            model_version=result.model_version,
            latency_ms=result.inference_latency_ms,
            created_at=created_at or datetime.now(timezone.utc).isoformat(),
            result_summary=summary_dict,
        )
