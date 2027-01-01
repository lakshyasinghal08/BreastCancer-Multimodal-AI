"""Advanced Explainable AI service: Counterfactual Reasoning, What-If Simulation & Modality Impact."""

from __future__ import annotations

import base64
import json
import sqlite3
import threading
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..core.exceptions import MammoSenseAPIError, PayloadValidationError, ResourceNotFoundError
from ..core.logging import get_logger
from ..database.models import DiagnosticReport, ReportRepository, User
from ..demo import DemoLoader, DemoRepository
from ..schemas.cdss import PredictResponse
from ..schemas.counterfactual import (
    EXPLAINABILITY_SAFETY_NOTICE,
    CounterfactualFactorItem,
    CounterfactualResponse,
    CounterfactualScenarioState,
    ModalityImpactItem,
    ModalityImpactResponse,
    ReasoningStepItem,
    SimulationRequest,
    SimulationResponse,
)
from .inference_service import CDSSInferenceService, MODALITY_META

logger = get_logger("mammosense.counterfactual")

_MODALITY_KEY_MAP = {m[1]: m for m in MODALITY_META}
_SIM_SNAPSHOT_CACHE: Dict[str, Tuple[PredictResponse, Dict[str, Any]]] = {}
_CACHE_LOCK = threading.RLock()


class CounterfactualService:
    """Orchestrates real PyTorch counterfactual search, what-if simulation & modality impact."""

    def __init__(self, inference_service: CDSSInferenceService) -> None:
        self._inference_service = inference_service
        self._demo_repo = DemoRepository()
        self._demo_loader = DemoLoader(inference_service=inference_service, repository=self._demo_repo)

    def _is_known_demo(self, report_id: str) -> bool:
        key = report_id.strip().lower()
        return any(item.demo_case_id == key for item in self._demo_repo.list_cases().cases)

    def _resolve_case_context(
        self,
        *,
        report_id: str,
        current_user: Optional[User],
        db: sqlite3.Connection,
    ) -> Tuple[bool, str, PredictResponse, Dict[str, Any]]:
        """Resolve either a synthetic demo_case_id (public) or a persisted report_id (RBAC-enforced)."""
        if self._is_known_demo(report_id):
            key = report_id.strip().lower()
            with _CACHE_LOCK:
                cached = _SIM_SNAPSHOT_CACHE.get(key)
                if cached is not None:
                    return True, key, cached[0].model_copy(deep=True), dict(cached[1])

            spec = self._demo_repo.get_spec(key)
            payload = self._demo_loader.load_case_payload(spec.demo_case_id)
            image_bytes = {
                im.modality_key: (im.filename, base64.b64decode(im.base64_data))
                for im in payload.images
            }
            tabular_texts: Dict[str, Optional[str]] = {
                "clinical": json.dumps(payload.clinical_data) if payload.clinical_data else None,
                "ehr": json.dumps(payload.ehr_data) if payload.ehr_data else None,
                "rna_cnv": json.dumps(payload.rna_cnv_data) if payload.rna_cnv_data else None,
            }
            base_pred, snapshot = self._inference_service.predict_with_snapshot(
                image_bytes=image_bytes,
                tabular_texts=tabular_texts,
                task_type=spec.task_type,
            )
            base_pred.missing_modalities = [m.modality_key for m in base_pred.modality_breakdown if not m.present]
            with _CACHE_LOCK:
                _SIM_SNAPSHOT_CACHE[key] = (base_pred.model_copy(deep=True), dict(snapshot))
            return True, spec.demo_case_id, base_pred, snapshot

        # Persisted clinical report requires authenticated RBAC access
        found = ReportRepository.get_by_id(db, report_id)
        if found is None:
            raise ResourceNotFoundError(
                f"Diagnostic report {report_id!r} not found.",
                error_code="REPORT_NOT_FOUND",
            )
        if current_user is None:
            raise MammoSenseAPIError(
                detail="Authentication is required to inspect saved clinical report simulations.",
                status_code=401,
                error_code="AUTH_REQUIRED",
            )
        rep: DiagnosticReport = found["report"]
        if current_user.role.lower() != "admin" and rep.user_id != current_user.id:
            raise MammoSenseAPIError(
                detail="You do not have permission to access this clinical report's simulations.",
                status_code=403,
                error_code="REPORT_ACCESS_DENIED",
            )

        summary = dict(rep.result_summary or {})
        snapshot = summary.get("simulation_snapshot")
        if not isinstance(snapshot, dict) or not snapshot.get("tokens_7"):
            raise MammoSenseAPIError(
                detail="Live simulation snapshot is unavailable for this legacy report; re-run analysis on the case to enable interactive simulations.",
                status_code=422,
                error_code="SIMULATION_SNAPSHOT_UNAVAILABLE",
            )

        baseline = self._inference_service.simulate_from_snapshot(snapshot)
        # Preserve original tabular attributions & metadata from saved summary if richer
        if not baseline.tabular_attributions and summary.get("tabular_attributions"):
            from ..schemas import TabularAttributionBundle

            baseline.tabular_attributions = [
                TabularAttributionBundle(**item) for item in summary["tabular_attributions"]
            ]
        return False, rep.id, baseline, snapshot

    @staticmethod
    def _to_scenario_state(pred: PredictResponse) -> CounterfactualScenarioState:
        active = [b.modality_key for b in pred.modality_breakdown if b.present]
        masked = [b.modality_key for b in pred.modality_breakdown if not b.present]
        weights = {b.modality_key: round(float(b.attention_weight), 6) for b in pred.modality_breakdown}
        return CounterfactualScenarioState(
            prediction=pred.predicted_class,
            predicted_label=pred.predicted_label,
            confidence=round(float(pred.calibrated_probability), 6),
            confidence_pct=round(float(pred.calibrated_probability) * 100.0, 2),
            raw_probability=round(float(pred.raw_probability), 6),
            mc_std=round(float(pred.mc_std), 6),
            agreement_pct=round(float(pred.agreement_pct), 1),
            triage_tier=pred.triage_tier,
            active_modalities=active,
            masked_modalities=masked,
            modality_weights=weights,
        )

    @staticmethod
    def _build_timeline(pred: PredictResponse, extra_note: Optional[str] = None) -> List[ReasoningStepItem]:
        active = [b for b in pred.modality_breakdown if b.present]
        masked = [b for b in pred.modality_breakdown if not b.present]
        sorted_active = sorted(active, key=lambda x: -x.influence_pct)
        dom = sorted_active[0] if sorted_active else None
        dom_str = f"{dom.display_name} ({dom.influence_pct:.1f}%)" if dom else "N/A"
        mask_str = f"[{', '.join(str(x) for x in pred.availability_mask)}]"

        return [
            ReasoningStepItem(
                step_number=1,
                stage="Input Data",
                title="Modality Ingestion & Availability Check",
                status="completed",
                clinician_description=f"{len(active)} clinical inputs received; {len(masked)} unavailable inputs safely excluded.",
                researcher_description=f"7-bit binary availability mask M_i={mask_str} validated prior to feature encoding.",
                metric_badge=f"{len(active)}/7 Active",
            ),
            ReasoningStepItem(
                step_number=2,
                stage="Feature Extraction",
                title="Detached Modality-Specific Encoding",
                status="completed",
                clinician_description="Each scan or biomarker panel is analyzed independently by its specialized sub-model.",
                researcher_description="Active CNN/MLP extractors project inputs into R^128 embeddings (EHR-33 / RNA PCA-16).",
                metric_badge="d = 128 Latent",
            ),
            ReasoningStepItem(
                step_number=3,
                stage="Multimodal Fusion",
                title="Masked Adaptive Cross-Modality Integration",
                status="completed",
                clinician_description="Provided findings are combined into one unified summary without zero-padding distortion.",
                researcher_description="LayerNorm shared projection with -inf masking across M_i == 0 slots before softmax normalization.",
                metric_badge="0% Missing Leakage",
            ),
            ReasoningStepItem(
                step_number=4,
                stage="Attention Weighting",
                title="Modality Influence Allocation",
                status="completed",
                clinician_description=f"Primary driver identified: {dom_str}.",
                researcher_description=f"Learned gated attention weights assigned highest normalized score to {dom_str}.",
                metric_badge=dom_str,
            ),
            ReasoningStepItem(
                step_number=5,
                stage="Prediction",
                title="Calibrated Output & Uncertainty Check",
                status="completed",
                clinician_description=f"AI outputs {pred.predicted_class} ({pred.calibrated_probability * 100:.1f}%) under {pred.triage_tier}.",
                researcher_description=(
                    f"Temperature-scaled p={pred.calibrated_probability:.4f} (raw={pred.raw_probability:.4f}, "
                    f"T={pred.temperature_used:.2f}), MC std={pred.mc_std:.4f}."
                ),
                metric_badge=f"{pred.calibrated_probability * 100:.1f}%",
            ),
            ReasoningStepItem(
                step_number=6,
                stage="Explainability",
                title="XAI & Counterfactual Verification",
                status="completed",
                clinician_description=extra_note or "Spatial heatmaps, feature importance, and what-if sensitivities computed.",
                researcher_description=extra_note or "Grad-CAM/Grad-CAM++, permutation SHAP, and leave-one-out counterfactual delta verified.",
                metric_badge="Grounded XAI",
            ),
        ]

    def _run_counterfactual_feature_probe(
        self,
        snapshot: Dict[str, Any],
        baseline: PredictResponse,
    ) -> List[Tuple[CounterfactualFactorItem, PredictResponse]]:
        """Probe shifting top SHAP drivers toward benign/neutral reference or opposite values."""
        results: List[Tuple[CounterfactualFactorItem, PredictResponse]] = []
        tab_texts = dict(snapshot.get("tabular_texts") or {})

        for bundle in baseline.tabular_attributions:
            mod_k = bundle.modality_key
            raw_json = tab_texts.get(mod_k)
            if not raw_json or not bundle.top_features:
                continue

            # Pick top feature whose sign aligns with pushing prediction away from current side
            target_feat = bundle.top_features[0]
            if baseline.predicted_label == 1:
                pos_feats = [f for f in bundle.top_features if f.shap_value > 0]
                if pos_feats:
                    target_feat = pos_feats[0]
            else:
                neg_feats = [f for f in bundle.top_features if f.shap_value < 0]
                if neg_feats:
                    target_feat = neg_feats[0]

            # Derive counterfactual value toward background neutral / attenuated value
            cur_val = float(target_feat.feature_value)
            if mod_k == "clinical" and target_feat.feature_name in self._inference_service.clin_cols:
                idx = self._inference_service.clin_cols.index(target_feat.feature_name)
                bg_z = float(self._inference_service.clin_bg.mean(dim=0)[idx].item())
                cf_raw = self._inference_service.clin_encoder.means[idx] + (
                    bg_z * self._inference_service.clin_encoder.stds[idx]
                )
                cf_val = round(float(cf_raw), 4)
            elif mod_k == "rna_cnv":
                # Pull dominant PCA coordinate toward neutral opposite sign
                cf_val = round(-cur_val * 0.8 if abs(cur_val) > 0.25 else -1.5, 4)
            else:
                cf_val = round(cur_val * 0.55 if abs(cur_val) > 0.2 else 0.0, 4)

            if abs(cf_val - cur_val) < 1e-4:
                continue

            sim_pred = self._inference_service.simulate_from_snapshot(
                snapshot,
                modified_features={f"{mod_k}.{target_feat.feature_name}": cf_val},
            )
            p_delta = round(float(sim_pred.calibrated_probability - baseline.calibrated_probability), 6)
            conf_delta = round(p_delta * 100.0, 2)
            flips = sim_pred.predicted_label != baseline.predicted_label
            direction_word = "decreases" if p_delta < 0 else "increases"

            item = CounterfactualFactorItem(
                factor_type="feature",
                name=target_feat.feature_name,
                display_name=f"{bundle.display_name}: {target_feat.feature_name}",
                current_value=f"{cur_val:.4g}",
                counterfactual_value=f"{cf_val:.4g}",
                probability_delta=p_delta,
                confidence_delta_pct=conf_delta,
                flips_prediction=flips,
                description=(
                    f"Shifting {target_feat.feature_name} from {cur_val:.3g} to {cf_val:.3g} {direction_word} "
                    f"the model's predicted risk probability by {abs(conf_delta):.1f} percentage points"
                    + (" (flipping the predicted class)." if flips else ".")
                ),
            )
            results.append((item, sim_pred))
        return results

    def generate_counterfactual(
        self,
        *,
        report_id: str,
        current_user: Optional[User],
        db: sqlite3.Connection,
    ) -> CounterfactualResponse:
        is_demo, resolved_id, baseline, snapshot = self._resolve_case_context(
            report_id=report_id, current_user=current_user, db=db
        )
        before_state = self._to_scenario_state(baseline)
        active_mods = list(before_state.active_modalities)

        candidates: List[Tuple[CounterfactualFactorItem, PredictResponse]] = []

        # 1. Leave-one-out modality removals when > 1 modality is active
        if len(active_mods) > 1:
            for m_key in active_mods:
                disp = _MODALITY_KEY_MAP[m_key][2]
                sim_pred = self._inference_service.simulate_from_snapshot(
                    snapshot, removed_modalities=[m_key]
                )
                p_delta = round(float(sim_pred.calibrated_probability - baseline.calibrated_probability), 6)
                conf_delta = round(p_delta * 100.0, 2)
                flips = sim_pred.predicted_label != baseline.predicted_label
                direction = "drops" if p_delta < 0 else "rises"
                item = CounterfactualFactorItem(
                    factor_type="modality",
                    name=m_key,
                    display_name=disp,
                    current_value="Present",
                    counterfactual_value="Excluded",
                    probability_delta=p_delta,
                    confidence_delta_pct=conf_delta,
                    flips_prediction=flips,
                    description=(
                        f"Without {disp}, predicted risk probability {direction} by {abs(conf_delta):.1f}% "
                        f"({baseline.calibrated_probability * 100:.1f}% → {sim_pred.calibrated_probability * 100:.1f}%)"
                        + (" and reverses the predicted outcome." if flips else ".")
                    ),
                )
                candidates.append((item, sim_pred))

        # 2. SHAP-guided tabular feature counterfactuals
        candidates.extend(self._run_counterfactual_feature_probe(snapshot, baseline))

        # 3. Also evaluate combined shift across top tabular features if single shifts did not flip
        if candidates and not any(c[0].flips_prediction for c in candidates) and baseline.tabular_attributions:
            combined_mods: Dict[str, Any] = {}
            for item, _ in [c for c in candidates if c[0].factor_type == "feature"]:
                combined_mods[item.name] = float(item.counterfactual_value)
            if len(combined_mods) >= 1 and len(active_mods) >= 1:
                sim_combo = self._inference_service.simulate_from_snapshot(
                    snapshot,
                    modified_features=combined_mods,
                )
                p_delta = round(float(sim_combo.calibrated_probability - baseline.calibrated_probability), 6)
                conf_delta = round(p_delta * 100.0, 2)
                flips = sim_combo.predicted_label != baseline.predicted_label
                candidates.append(
                    (
                        CounterfactualFactorItem(
                            factor_type="feature",
                            name="combined_biomarkers",
                            display_name="Combined Top Biomarker Profile Shift",
                            current_value="Observed Biomarker Profile",
                            counterfactual_value="Neutralized Top Feature Drivers",
                            probability_delta=p_delta,
                            confidence_delta_pct=conf_delta,
                            flips_prediction=flips,
                            description=(
                                f"Jointly shifting {len(combined_mods)} top tabular feature(s) toward baseline reference "
                                f"changes predicted probability by {conf_delta:+.1f} percentage points."
                            ),
                        ),
                        sim_combo,
                    )
                )

        if candidates:
            # Prefer scenario that flips prediction or produces largest move toward opposite side
            best_pair = max(
                candidates,
                key=lambda pair: (1 if pair[0].flips_prediction else 0, abs(pair[0].probability_delta)),
            )
            best_factor, best_pred = best_pair
        else:
            # Unimodal imaging-only case where modality cannot be removed and no tabular inputs exist
            best_pred = baseline
            best_factor = CounterfactualFactorItem(
                factor_type="modality",
                name=active_mods[0] if active_mods else "imaging",
                display_name="Single Active Imaging Modality",
                current_value="Only 1 modality provided",
                counterfactual_value="Additional modality required",
                probability_delta=0.0,
                confidence_delta_pct=0.0,
                flips_prediction=False,
                description="Only a single modality is present; adding complementary clinical or imaging data is needed for multi-source counterfactual perturbation.",
            )
            candidates.append((best_factor, best_pred))

        after_state = self._to_scenario_state(best_pred)
        prob_delta = round(float(best_pred.calibrated_probability - baseline.calibrated_probability), 6)
        conf_change = round(prob_delta * 100.0, 2)
        boundary_dist = round(abs(float(baseline.calibrated_probability) - 0.5), 4)
        flips = best_pred.predicted_label != baseline.predicted_label

        if boundary_dist >= 0.25 and not flips:
            robustness = "High Stability — Decision remains consistent away from the 0.50 boundary across tested perturbations."
        elif flips or boundary_dist < 0.12:
            robustness = "Boundary-Sensitive — Prediction lies close to the 0.50 threshold or flips under tested counterfactual changes."
        else:
            robustness = "Moderate Stability — Confidence shifts meaningfully when primary drivers change."

        important_factors = [c[0] for c in sorted(candidates, key=lambda x: -abs(x[0].probability_delta))]
        if flips:
            summary_txt = (
                f"Counterfactual Reversal Found: Under '{best_factor.display_name}', the model prediction changes "
                f"from {baseline.predicted_class} ({before_state.confidence_pct:.1f}%) to "
                f"{best_pred.predicted_class} ({after_state.confidence_pct:.1f}%)."
            )
        else:
            summary_txt = (
                f"Closest Counterfactual Perturbation ('{best_factor.display_name}'): shifts predicted risk probability "
                f"by {conf_change:+.1f} percentage points ({before_state.confidence_pct:.1f}% → {after_state.confidence_pct:.1f}%), "
                f"retaining {best_pred.predicted_class}."
            )

        clinician_summary = (
            f"Currently, the AI estimates {baseline.predicted_class} with {before_state.confidence_pct:.1f}% confidence. "
            + best_factor.description
            + " Note: these sensitivity checks describe how the AI reacts to different data inputs, not medical treatment recommendations."
        )
        researcher_detail = (
            f"Decision boundary margin |p - 0.5| = {boundary_dist:.4f}; baseline p_cal={baseline.calibrated_probability:.4f}, "
            f"mc_std={baseline.mc_std:.4f}. Top counterfactual factor '{best_factor.name}' yielded Δp={prob_delta:+.4f} "
            f"({len(important_factors)} real PyTorch forward perturbations evaluated)."
        )

        return CounterfactualResponse(
            report_id=resolved_id,
            is_demo=is_demo,
            task_type=baseline.task_type,
            current_prediction=before_state,
            alternative_scenario=after_state,
            confidence_change=conf_change,
            probability_delta=prob_delta,
            flips_prediction=flips,
            decision_boundary_distance=boundary_dist,
            robustness_assessment=robustness,
            important_factors=important_factors,
            counterfactual_summary=summary_txt,
            clinician_summary=clinician_summary,
            researcher_detail=researcher_detail,
            reasoning_timeline=self._build_timeline(baseline, best_factor.description),
            safety_notice=EXPLAINABILITY_SAFETY_NOTICE,
        )

    def run_simulation(
        self,
        *,
        report_id: str,
        request: SimulationRequest,
        current_user: Optional[User],
        db: sqlite3.Connection,
    ) -> SimulationResponse:
        is_demo, resolved_id, baseline, snapshot = self._resolve_case_context(
            report_id=report_id, current_user=current_user, db=db
        )
        before_state = self._to_scenario_state(baseline)

        sim_pred = self._inference_service.simulate_from_snapshot(
            snapshot,
            removed_modalities=request.removed_modalities,
            modified_features=request.modified_features,
        )
        after_state = self._to_scenario_state(sim_pred)

        p_delta = round(float(sim_pred.calibrated_probability - baseline.calibrated_probability), 6)
        diff_pct = round(p_delta * 100.0, 2)
        removed_clean = [m.strip().lower() for m in request.removed_modalities if m.strip()]

        if removed_clean and request.modified_features:
            change_desc = f"removing {', '.join(removed_clean)} and modifying {len(request.modified_features)} feature(s)"
        elif removed_clean:
            change_desc = f"removing {', '.join(removed_clean)}"
        elif request.modified_features:
            change_desc = f"modifying {', '.join(request.modified_features.keys())}"
        else:
            change_desc = "keeping all original inputs unchanged"

        flips = sim_pred.predicted_label != baseline.predicted_label
        if abs(diff_pct) < 0.2:
            impact_phrase = "produced virtually unchanged model probability, indicating high redundancy across remaining inputs."
        elif diff_pct < 0:
            impact_phrase = f"reduced predicted risk probability by {abs(diff_pct):.1f} percentage points ({before_state.confidence_pct:.1f}% → {after_state.confidence_pct:.1f}%)."
        else:
            impact_phrase = f"increased predicted risk probability by {diff_pct:.1f} percentage points ({before_state.confidence_pct:.1f}% → {after_state.confidence_pct:.1f}%)."

        explanation = (
            f"What-If Simulation ({change_desc}): {impact_phrase} "
            + (f"Outcome class shifted to {sim_pred.predicted_class}." if flips else f"Outcome class remained {sim_pred.predicted_class}.")
        )
        clinician_exp = (
            f"If we re-run the AI after {change_desc}, estimated risk moves from {before_state.confidence_pct:.1f}% to "
            f"{after_state.confidence_pct:.1f}% ({sim_pred.predicted_class}). "
            + (
                f"Uncertainty changed from σ={baseline.mc_std:.3f} to σ={sim_pred.mc_std:.3f}, showing how much the removed/modified input stabilized confidence."
                if removed_clean
                else "Feature adjustments directly propagated through the calibrated multimodal model."
            )
        )
        researcher_exp = (
            f"Real PyTorch simulation via Unified7ModalityFusionNet: active_mask={sim_pred.availability_mask}, "
            f"p_cal: {baseline.calibrated_probability:.4f} → {sim_pred.calibrated_probability:.4f} (Δ={p_delta:+.4f}), "
            f"mc_std: {baseline.mc_std:.4f} → {sim_pred.mc_std:.4f}, triage={sim_pred.triage_tier}."
        )

        return SimulationResponse(
            report_id=resolved_id,
            is_demo=is_demo,
            task_type=baseline.task_type,
            new_prediction=sim_pred.predicted_class,
            predicted_label=sim_pred.predicted_label,
            confidence=round(float(sim_pred.calibrated_probability), 6),
            confidence_pct=round(float(sim_pred.calibrated_probability) * 100.0, 2),
            difference=diff_pct,
            probability_delta=p_delta,
            explanation=explanation,
            clinician_explanation=clinician_exp,
            researcher_explanation=researcher_exp,
            before=before_state,
            after=after_state,
            removed_modalities=removed_clean,
            modified_features=dict(request.modified_features),
            modality_breakdown_after=sim_pred.modality_breakdown,
            timeline_steps=self._build_timeline(sim_pred, explanation),
            safety_notice=EXPLAINABILITY_SAFETY_NOTICE,
        )

    def get_modality_impact(
        self,
        *,
        report_id: str,
        current_user: Optional[User],
        db: sqlite3.Connection,
    ) -> ModalityImpactResponse:
        is_demo, resolved_id, baseline, snapshot = self._resolve_case_context(
            report_id=report_id, current_user=current_user, db=db
        )
        active_mods = [b.modality_key for b in baseline.modality_breakdown if b.present]
        gradcam_mods = {g.modality_key for g in baseline.gradcam_overlays}
        shap_mods = {t.modality_key for t in baseline.tabular_attributions}

        impacts: List[ModalityImpactItem] = []
        for item in baseline.modality_breakdown:
            m_key = item.modality_key
            loo_delta: Optional[float] = None
            loo_pred: Optional[str] = None
            flips = False

            if item.present and len(active_mods) > 1:
                sim_drop = self._inference_service.simulate_from_snapshot(
                    snapshot, removed_modalities=[m_key]
                )
                loo_delta = round(
                    (float(sim_drop.calibrated_probability) - float(baseline.calibrated_probability)) * 100.0, 2
                )
                loo_pred = sim_drop.predicted_class
                flips = sim_drop.predicted_label != baseline.predicted_label

            if item.present:
                plain_exp = (
                    f"{item.display_name} contributed {item.influence_pct:.1f}% of the gated fusion weight. "
                    + (
                        f"Excluding it changes risk confidence by {loo_delta:+.1f} percentage points ({loo_pred})."
                        if loo_delta is not None
                        else "It is the sole provided input for this case."
                    )
                )
                res_detail = (
                    f"Slot M[{item.slot_index}]=1; softmax weight w={item.attention_weight:.6f} "
                    f"({item.influence_pct:.1f}%); source={item.source_type}"
                    + (f"; LOO Δconf={loo_delta:+.2f} pp" if loo_delta is not None else "; single-modality baseline")
                )
            else:
                plain_exp = f"{item.display_name} was not supplied and contributed 0.0% weight via adaptive masking."
                res_detail = f"Slot M[{item.slot_index}]=0; -inf logit mask enforced w={item.attention_weight:.6f} (strict zero)."

            impacts.append(
                ModalityImpactItem(
                    modality=m_key,
                    display_name=item.display_name,
                    source_type=item.source_type,
                    present=item.present,
                    attention_weight=round(float(item.attention_weight), 6),
                    importance=round(float(item.influence_pct), 2),
                    leave_one_out_confidence_delta=loo_delta,
                    leave_one_out_prediction=loo_pred,
                    flips_if_removed=flips,
                    plain_explanation=plain_exp,
                    researcher_detail=res_detail,
                    xai_available=(m_key in gradcam_mods or m_key in shap_mods),
                )
            )

        present_impacts = sorted([i for i in impacts if i.present], key=lambda x: -x.importance)
        top = present_impacts[0] if present_impacts else impacts[0]

        return ModalityImpactResponse(
            report_id=resolved_id,
            is_demo=is_demo,
            task_type=baseline.task_type,
            prediction=baseline.predicted_class,
            baseline_confidence=round(float(baseline.calibrated_probability), 6),
            baseline_confidence_pct=round(float(baseline.calibrated_probability) * 100.0, 2),
            modality=top.modality,
            importance=top.importance,
            attention_weight=top.attention_weight,
            impacts=impacts,
            feature_drivers=baseline.tabular_attributions,
            reasoning_timeline=self._build_timeline(baseline),
            safety_notice=EXPLAINABILITY_SAFETY_NOTICE,
        )
