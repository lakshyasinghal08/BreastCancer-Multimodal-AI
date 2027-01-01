"""AI Clinical Assistant Service: grounded clinical reasoning, reliability grading & safe Q&A.

Strictly grounded in verified report predictions, calibrated probabilities, Monte Carlo
uncertainty, gated attention breakdowns, permutation SHAP attributions, and visual XAI
metadata. Never sends raw patient data externally, never retrains or mutates ML outputs,
never prescribes medications/treatments, and includes mandatory medical safety disclaimers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from ..core.exceptions import PayloadValidationError
from ..schemas.assistant import (
    MEDICAL_SAFETY_NOTICE,
    AssistantChatResponse,
    AssistantConfidenceAnalysis,
    AssistantContributingFactor,
    AssistantEvidenceSection,
    AssistantMissingInfoRecommendation,
    AssistantPredictionSummary,
    AssistantReasoningSection,
    ClinicalAssistantReportResponse,
)

# Modality domain descriptions anchored strictly to the 7-modality MammoSense architecture
_MODALITY_LABELS: Dict[str, str] = {
    "mammography": "Mammography (CBIS-DDSM)",
    "ultrasound": "Ultrasound (BUSI)",
    "histopathology": "Histopathology (H&E WSI)",
    "mri": "Breast MRI (DCE-MRI)",
    "clinical": "Clinical FNA Biomarkers (WBCD)",
    "ehr": "EHR Clinical Record",
    "rna_cnv": "Genomic RNA_CNV (PCA-16)",
}

_MODALITY_COMPLEMENT_REASON: Dict[str, str] = {
    "mammography": "Mammography adds microcalcification and density morphology cues for screening.",
    "ultrasound": "Breast ultrasound adds lesion margin, echogenicity, and non-ionizing tissue contrast.",
    "histopathology": "Histopathology provides cellular morphology and architectural tissue grading confirmation.",
    "mri": "Contrast Breast MRI contributes multi-slice spatial vascularity and extent-of-disease context.",
    "clinical": "Clinical FNA biomarkers supply 30 cytomorphometric measurements (e.g., radius, texture, concavity).",
    "ehr": "Structured EHR fields provide hormone receptor, patient age, and staging context.",
    "rna_cnv": (
        "Genomic RNA_CNV adds molecular pathway signal, though in small cohorts PCA-16 molecular cues "
        "should be correlated cautiously with pathology and imaging."
    ),
}

# Task-specific ordering of which missing modalities are most informative
_TASK_PRIORITY: Dict[str, List[str]] = {
    "diagnosis": ["mammography", "ultrasound", "clinical", "histopathology", "mri", "ehr", "rna_cnv"],
    "t_stage": ["mri", "histopathology", "ehr", "rna_cnv", "clinical", "mammography", "ultrasound"],
    "survival": ["ehr", "rna_cnv", "histopathology", "mri", "clinical", "mammography", "ultrasound"],
}

# Treatment / prescription guard patterns (Feature 12 medical safety rule)
_TREATMENT_BLOCK_RE = re.compile(
    r"\b(prescrib|dosage|mg|chemotherapy regimen|which drug|what medicine|cure|"
    r"radiation dose|surgery date|tamoxifen|trastuzumab|paclitaxel|doxorubicin|"
    r"treat\s+me|should\s+we\s+start\s+chemo)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GroundedCaseContext:
    """Sanitized, strictly verified report context passed to reasoning/chat templates."""

    report_id: str
    case_id: str
    patient_identifier: str
    task_type: str
    prediction: str
    predicted_label: int
    confidence: float
    uncertainty: float
    agreement_pct: float
    triage_tier: str
    triage_code: str
    triage_action_headline: str
    triage_risk_band: str
    triage_rationale: str
    recommended_next_step: str
    model_version: str
    latency_ms: float
    created_at: str
    modalities_used: List[str]
    missing_modalities: List[str]
    modality_breakdown: List[Dict[str, Any]]
    tabular_attributions: List[Dict[str, Any]]
    visual_xai_modalities: List[Dict[str, Any]]
    patient_notes: Optional[str] = None
    is_demo: bool = False


class ClinicalAssistantService:
    """Stateless reasoning & safe conversational assistant grounded in verified report evidence."""

    @staticmethod
    def _modality_name(key: str) -> str:
        return _MODALITY_LABELS.get(key, key.replace("_", " ").title())

    @staticmethod
    def _derive_risk_level(ctx: GroundedCaseContext) -> str:
        p = ctx.confidence
        if ctx.triage_code == "tier-3" or ctx.uncertainty > 0.14 or 0.44 <= p <= 0.56:
            return "Borderline / Uncertain"
        if p >= 0.70:
            return "High Risk"
        if p >= 0.50:
            return "Elevated / Moderate Risk"
        if p <= 0.30:
            return "Low Risk"
        return "Low-to-Moderate Risk"

    @staticmethod
    def _derive_stability(uncertainty: float) -> str:
        if uncertainty <= 0.08:
            return "High"
        if uncertainty <= 0.14:
            return "Moderate"
        return "Borderline"

    @staticmethod
    def _compute_confidence_analysis(ctx: GroundedCaseContext) -> AssistantConfidenceAnalysis:
        active_count = len(ctx.modalities_used)
        completeness_pct = round((active_count / 7.0) * 100.0, 1)
        stability = ClinicalAssistantService._derive_stability(ctx.uncertainty)
        ai_conf_pct = round(max(ctx.confidence, 1.0 - ctx.confidence) * 100.0, 1)

        has_attn = len(ctx.modality_breakdown) > 0
        has_xai = bool(ctx.tabular_attributions or ctx.visual_xai_modalities)
        if has_attn and has_xai:
            xai_score = min(98.0, 82.0 + active_count * 4.0)
        elif has_attn:
            xai_score = min(88.0, 74.0 + active_count * 3.0)
        else:
            xai_score = 70.0

        # Composite reliability grade (presentational trust indicator — does NOT modify model probability)
        if stability == "High" and ai_conf_pct >= 72.0 and active_count >= 3:
            grade = "A"
        elif stability != "Borderline" and ai_conf_pct >= 62.0 and active_count >= 2:
            grade = "B"
        elif active_count >= 2 and ctx.uncertainty <= 0.18:
            grade = "C"
        else:
            grade = "D"

        rationale = (
            f"Overall Grade {grade} reflects {stability.lower()} Monte Carlo stability "
            f"(σ = {ctx.uncertainty:.4f}, {ctx.agreement_pct:.0f}% inter-pass agreement), "
            f"{completeness_pct:.0f}% 7-slot modality completeness ({active_count}/7 active), "
            f"and {ai_conf_pct:.1f}% calibrated decision conviction."
        )
        return AssistantConfidenceAnalysis(
            ai_confidence_pct=ai_conf_pct,
            model_stability=stability,
            mc_uncertainty_std=round(ctx.uncertainty, 4),
            mc_agreement_pct=round(ctx.agreement_pct, 1),
            data_completeness_pct=completeness_pct,
            active_modality_count=active_count,
            total_modality_slots=7,
            explainability_score_pct=round(xai_score, 1),
            overall_reliability_grade=grade,
            reliability_rationale=rationale,
        )

    @staticmethod
    def _build_evidence(ctx: GroundedCaseContext) -> AssistantEvidenceSection:
        active = sorted(
            [m for m in ctx.modality_breakdown if m.get("present")],
            key=lambda m: -float(m.get("influence_pct") or 0.0),
        )
        visual_by_key = {v.get("modality_key"): v for v in ctx.visual_xai_modalities}
        tab_by_key = {t.get("modality_key"): t for t in ctx.tabular_attributions}

        factors: List[AssistantContributingFactor] = []
        top_biomarkers: List[str] = []
        visual_summaries: List[str] = []

        for item in active:
            mkey = str(item.get("modality_key", ""))
            dname = str(item.get("display_name") or ClinicalAssistantService._modality_name(mkey))
            attn_w = float(item.get("attention_weight") or 0.0)
            inf_pct = float(item.get("influence_pct") or 0.0)
            drivers: List[str] = []

            if mkey in visual_by_key:
                v_prob = float(visual_by_key[mkey].get("predicted_modality_prob") or 0.0)
                line = f"{dname}: unimodal signal {(v_prob * 100):.1f}% (Grad-CAM inspected)"
                drivers.append(line)
                visual_summaries.append(line)

            if mkey in tab_by_key:
                feats = list(tab_by_key[mkey].get("top_features") or [])[:4]
                for f in feats:
                    fname = str(f.get("feature_name", ""))
                    sval = float(f.get("shap_value") or 0.0)
                    direction = "↑ risk" if sval >= 0 else "↓ risk"
                    drv = f"{fname} ({direction}, SHAP {sval:+.4f})"
                    drivers.append(drv)
                    if len(top_biomarkers) < 8:
                        top_biomarkers.append(drv)

            if not drivers:
                drivers.append(f"Active representation contributed {inf_pct:.1f}% gated attention weight")

            factors.append(
                AssistantContributingFactor(
                    modality_key=mkey,
                    display_name=dname,
                    attention_weight=round(attn_w, 4),
                    influence_pct=round(inf_pct, 1),
                    role_summary=str(item.get("plain_status") or f"{inf_pct:.1f}% gated contribution"),
                    key_drivers=drivers,
                )
            )

        dominant_name = factors[0].display_name if factors else None
        dominant_pct = factors[0].influence_pct if factors else None

        return AssistantEvidenceSection(
            dominant_modality=dominant_name,
            dominant_influence_pct=dominant_pct,
            top_contributing_factors=factors,
            top_biomarker_drivers=top_biomarkers,
            visual_xai_summary=visual_summaries,
        )

    @staticmethod
    def _build_missing_recommendations(ctx: GroundedCaseContext) -> AssistantMissingInfoRecommendation:
        missing = list(ctx.missing_modalities)
        if not missing:
            return AssistantMissingInfoRecommendation(
                missing_modalities=[],
                improvement_potential="Complete (No Missing Modalities)",
                summary_recommendation="All 7 modality slots are already present; zero missing-modality imputation needed.",
                recommended_additions=[],
            )

        priority = _TASK_PRIORITY.get(ctx.task_type, _TASK_PRIORITY["t_stage"])
        ordered_missing = [m for m in priority if m in missing] + [m for m in missing if m not in priority]
        top_missing = ordered_missing[:3]

        additions = [
            f"{ClinicalAssistantService._modality_name(m)}: {_MODALITY_COMPLEMENT_REASON.get(m, 'Adds complementary cross-modal signal.')}"
            for m in top_missing
        ]

        if ctx.uncertainty > 0.14 or len(ctx.modalities_used) <= 2:
            potential = "High Value — Recommended Before Final Decision"
            summary = (
                f"Because {len(missing)} modalities are absent and model uncertainty is elevated "
                f"(σ = {ctx.uncertainty:.3f}), acquiring {ClinicalAssistantService._modality_name(ordered_missing[0])} "
                "could add complementary evidence and sharpen confidence."
            )
        else:
            potential = "Optional Complementary Context"
            summary = (
                f"Adding {ClinicalAssistantService._modality_name(ordered_missing[0])} may refine edge calibration "
                "because unavailable inputs currently carry exact 0.0% weight; however, active consensus is already stable."
            )

        return AssistantMissingInfoRecommendation(
            missing_modalities=[ClinicalAssistantService._modality_name(m) for m in ordered_missing],
            improvement_potential=potential,
            summary_recommendation=summary,
            recommended_additions=additions,
        )

    @staticmethod
    def _build_counter_evidence(ctx: GroundedCaseContext, evidence: AssistantEvidenceSection) -> tuple[str, str]:
        opp_label = (
            "Low Risk / Early Stage (T1)"
            if ctx.task_type == "t_stage" and ctx.predicted_label == 1
            else "High Risk / Invasive (T2+)"
            if ctx.task_type == "t_stage"
            else "Benign / Low Risk"
            if ctx.task_type == "diagnosis" and ctx.predicted_label == 1
            else "Malignant / Positive Screening"
            if ctx.task_type == "diagnosis"
            else "Low Survival Risk"
            if ctx.predicted_label == 1
            else "High Survival Risk"
        )
        title = f"Why not {opp_label}?"
        dom = evidence.dominant_modality or "the active modalities"
        dom_pct = f"{evidence.dominant_influence_pct:.1f}%" if evidence.dominant_influence_pct is not None else "majority"

        # Inspect tabular SHAP direction balancing positive vs negative cues
        pos_shaps: List[str] = []
        neg_shaps: List[str] = []
        for bundle in ctx.tabular_attributions:
            for feat in bundle.get("top_features") or []:
                sval = float(feat.get("shap_value") or 0.0)
                fname = str(feat.get("feature_name", ""))
                if sval > 0.01 and len(pos_shaps) < 2:
                    pos_shaps.append(f"{fname} ({sval:+.3f})")
                elif sval < -0.01 and len(neg_shaps) < 2:
                    neg_shaps.append(f"{fname} ({sval:+.3f})")

        if ctx.predicted_label == 1:
            counter_detail = (
                f"Protective features ({', '.join(neg_shaps)}) pulled slightly downward, "
                if neg_shaps
                else ""
            )
            body = (
                f"The model did not classify this case as {opp_label} because cumulative evidence across "
                f"{dom} ({dom_pct} attention weight)"
                + (f" and upward risk drivers ({', '.join(pos_shaps)}) " if pos_shaps else " ")
                + f"pushed calibrated probability to {ctx.confidence * 100:.1f}%. {counter_detail}"
                "overall multimodal patterns aligned more strongly with the positive class."
            )
        else:
            offset_detail = (
                f"Minor risk-elevating cues ({', '.join(pos_shaps)}) were outweighed by stronger protective patterns"
                if pos_shaps
                else "No strong positive-class activation outweighed baseline protective evidence"
            )
            body = (
                f"The model did not classify this case as {opp_label} because protective signals in "
                f"{dom} ({dom_pct} attention weight)"
                + (f" and negative-shift biomarkers ({', '.join(neg_shaps)}) " if neg_shaps else " ")
                + f"kept calibrated risk at {ctx.confidence * 100:.1f}%. {offset_detail}."
            )
        return title, body

    @staticmethod
    def build_report(ctx: GroundedCaseContext) -> ClinicalAssistantReportResponse:
        """Synthesize full structured clinical reasoning, scorecard, counter-evidence & review points."""
        risk_level = ClinicalAssistantService._derive_risk_level(ctx)
        evidence = ClinicalAssistantService._build_evidence(ctx)
        conf_analysis = ClinicalAssistantService._compute_confidence_analysis(ctx)
        missing_rec = ClinicalAssistantService._build_missing_recommendations(ctx)
        counter_title, counter_body = ClinicalAssistantService._build_counter_evidence(ctx, evidence)

        avail_names = [ClinicalAssistantService._modality_name(m) for m in ctx.modalities_used]
        missing_names = [ClinicalAssistantService._modality_name(m) for m in ctx.missing_modalities]
        dom_str = (
            f"{evidence.dominant_modality} ({evidence.dominant_influence_pct:.1f}% influence)"
            if evidence.dominant_modality and evidence.dominant_influence_pct is not None
            else f"{len(avail_names)} active modality input(s)"
        )

        # Build concise clinical narrative (Feature 1 prompt format)
        bullet_factors = [
            f"{i + 1}. {f.display_name}: {f.influence_pct:.1f}% attention contribution"
            + (f" ({f.key_drivers[0]})" if f.key_drivers else "")
            for i, f in enumerate(evidence.top_contributing_factors[:4])
        ]
        factors_text = "\n".join(bullet_factors) if bullet_factors else "Balanced across available inputs."
        missing_note = (
            f"{len(missing_names)} unavailable exam slot(s) were clamped cleanly to 0.0% influence."
            if missing_names
            else "All 7 modality channels were observed."
        )
        assistant_narrative = (
            f"MammoSense assessed patient {ctx.patient_identifier} as {ctx.prediction} ({risk_level}, "
            f"{ctx.confidence * 100:.1f}% calibrated probability).\n\n"
            f"Key contributing evidence:\n{factors_text}\n\n"
            f"Reliability is Grade {conf_analysis.overall_reliability_grade} with "
            f"{conf_analysis.model_stability.lower()} Monte Carlo stability "
            f"({ctx.agreement_pct:.0f}% inter-pass agreement, σ = {ctx.uncertainty:.3f}). {missing_note}\n\n"
            f"Recommended clinician focus: {ctx.recommended_next_step}"
        )

        review_points = [
            f"Verify visual/tabular alignment across primary driver: {dom_str}.",
            (
                f"Correlate Grad-CAM/Grad-CAM++ highlighted tissue zones for "
                f"{', '.join(v.get('display_name', '') for v in ctx.visual_xai_modalities)}."
                if ctx.visual_xai_modalities
                else "Confirm cytologic / molecular feature measurements directly in pathology/EHR records."
            ),
            (
                "Escalate for specialist MDT / radiology confirmation and obtain missing complementary modalities before clinical action."
                if ctx.triage_code == "tier-3" or conf_analysis.model_stability == "Borderline"
                else "Confirm concordance with clinical history and physical examination before diagnostic sign-off."
            ),
        ]

        patient_profile_summary = (
            f"De-identified record {ctx.patient_identifier} evaluated under task '{ctx.task_type}' "
            f"with {len(avail_names)}/7 active diagnostic modalities."
            + (f" Clinical note: {ctx.patient_notes}" if ctx.patient_notes else "")
        )
        pred_interp = (
            f"Calibrated fusion output indicates {ctx.prediction} ({ctx.confidence * 100:.1f}% probability), "
            f"driven primarily by {dom_str}."
        )
        conf_interp = (
            f"{conf_analysis.model_stability} stability across {ctx.agreement_pct:.0f}% Monte Carlo passes "
            f"(σ = {ctx.uncertainty:.4f}); {ctx.triage_rationale}"
        )

        reasoning = AssistantReasoningSection(
            patient_profile_summary=patient_profile_summary,
            available_information=avail_names,
            missing_information_list=missing_names,
            prediction_interpretation=pred_interp,
            confidence_interpretation=conf_interp,
            main_contributing_factors=[
                f"{f.display_name} ({f.influence_pct:.1f}%)" for f in evidence.top_contributing_factors
            ],
            risk_level=risk_level,
            suggested_review_points=review_points,
            counter_evidence_title=counter_title,
            counter_evidence_explanation=counter_body,
        )

        pred_summary = AssistantPredictionSummary(
            report_id=ctx.report_id,
            patient_identifier=ctx.patient_identifier,
            task_type=ctx.task_type,
            prediction=ctx.prediction,
            predicted_label=ctx.predicted_label,
            confidence=round(ctx.confidence, 4),
            confidence_pct=round(ctx.confidence * 100.0, 1),
            risk_level=risk_level,
            triage_tier=ctx.triage_tier,
            triage_code=ctx.triage_code,
            triage_action_headline=ctx.triage_action_headline,
        )

        return ClinicalAssistantReportResponse(
            report_id=ctx.report_id,
            case_id=ctx.case_id,
            is_demo=ctx.is_demo,
            model_version=ctx.model_version,
            generated_at=datetime.now(timezone.utc).isoformat(),
            assistant_narrative=assistant_narrative,
            prediction_summary=pred_summary,
            clinical_reasoning=reasoning,
            evidence=evidence,
            confidence_analysis=conf_analysis,
            missing_information=missing_rec,
            review_points=review_points,
            safety_notice=MEDICAL_SAFETY_NOTICE,
        )

    @staticmethod
    def answer_question(ctx: GroundedCaseContext, question: str) -> AssistantChatResponse:
        """Answer clinician/evaluator questions strictly from grounded report & XAI context."""
        q_clean = question.strip()
        if not q_clean:
            raise PayloadValidationError("Question cannot be empty.", status_code=422)

        report = ClinicalAssistantService.build_report(ctx)
        q_low = q_clean.lower()

        # Safety restriction check (Feature 12): refuse autonomous diagnosis or prescription advice
        if _TREATMENT_BLOCK_RE.search(q_low):
            return AssistantChatResponse(
                report_id=ctx.report_id,
                question=q_clean,
                answer=(
                    "I cannot prescribe medications, recommend chemotherapy/surgical regimens, or make an independent "
                    "clinical diagnosis. Based on this case's model evaluation, MammoSense classified it as "
                    f"{ctx.prediction} ({ctx.confidence * 100:.1f}% calibrated probability, {ctx.triage_tier}) and recommends: "
                    f"{ctx.recommended_next_step}"
                ),
                supporting_evidence=[
                    f"Triage Status: {ctx.triage_tier}",
                    f"Recommended Review: {ctx.recommended_next_step}",
                ],
                context_scope=["safety_guardrail", "triage_tier"],
                safety_blocked=True,
                safety_notice=MEDICAL_SAFETY_NOTICE,
            )

        ev = report.evidence
        conf = report.confidence_analysis
        miss = report.missing_information
        factors = ev.top_contributing_factors
        dom = f"{ev.dominant_modality} ({ev.dominant_influence_pct:.1f}%)" if ev.dominant_modality else "available modalities"

        supporting: List[str] = []
        scope: List[str] = []

        # Intent 1: What happens if a specific modality is missing / dropped?
        asked_mod = None
        for mod_key, aliases in (
            ("mri", ("mri", "magnetic resonance")),
            ("histopathology", ("histopath", "pathology", "biopsy", "slide", "svs", "wsi")),
            ("mammography", ("mammogra", "mammo")),
            ("ultrasound", ("ultrasound", "busi", "sonogra")),
            ("clinical", ("clinical", "fna", "biomarker", "wbcd")),
            ("ehr", ("ehr", "electronic health", "receptor")),
            ("rna_cnv", ("genomic", "rna", "gene", "cnv")),
        ):
            if any(a in q_low for a in aliases) and any(
                w in q_low for w in ("missing", "absent", "without", "drop", "omit", "remove", "what happens", "if ")
            ):
                asked_mod = mod_key
                break

        if asked_mod is not None:
            m_name = ClinicalAssistantService._modality_name(asked_mod)
            found = next((f for f in factors if f.modality_key == asked_mod), None)
            if found is None:
                ans = (
                    f"{m_name} is already missing from this case's submission. MammoSense masked its attention gate "
                    f"to negative infinity prior to softmax, assigning it strictly 0.0% weight while normalizing the "
                    f"remaining {len(ctx.modalities_used)} active modality inputs ({conf.overall_reliability_grade} reliability). "
                    f"{_MODALITY_COMPLEMENT_REASON.get(asked_mod, '')}"
                )
            elif len(factors) <= 1:
                ans = (
                    f"{m_name} is currently the only active modality (100.0% influence). Omitting it would leave zero "
                    "observed inputs, preventing inference until at least one alternative exam or clinical record is supplied."
                )
            else:
                ans = (
                    f"In this case, {m_name} accounts for {found.influence_pct:.1f}% of the gated attention weight. "
                    f"If {m_name} were unavailable, MammoSense would clamp its gate to 0.0% without crashing and "
                    "re-normalize weights across the remaining active modalities; "
                    + (
                        "however, decision confidence would drop noticeably and Monte Carlo uncertainty could rise because it is a primary contributor."
                        if found.influence_pct >= 30.0
                        else "overall sensitivity should degrade modestly because the remaining modalities carry strong complementary weights."
                    )
                )
            supporting = [
                f"{f.display_name}: {f.influence_pct:.1f}% active weight" for f in factors[:4]
            ]
            scope = ["modality_breakdown", "missing_modality_gate"]
            return AssistantChatResponse(
                report_id=ctx.report_id,
                question=q_clean,
                answer=ans,
                supporting_evidence=supporting,
                context_scope=scope,
                safety_notice=MEDICAL_SAFETY_NOTICE,
            )

        # Intent 2: Which modality affected / contributed most?
        if any(k in q_low for k in ("which modality", "affected", "most", "dominant", "strongest", "top factor", "contribute")):
            top_list = ", ".join(f"{f.display_name} ({f.influence_pct:.1f}%)" for f in factors[:3])
            driver_note = (
                f" Top tabular biomarker drivers: {', '.join(ev.top_biomarker_drivers[:3])}."
                if ev.top_biomarker_drivers
                else ""
            )
            ans = (
                f"The most influential modality for this prediction was {dom}. "
                f"Active modality contributions ranked: {top_list}.{driver_note} "
                "Any absent modalities were mathematically gated to 0.0%."
            )
            supporting = [f"{f.display_name}: {f.influence_pct:.1f}%" for f in factors] + ev.top_biomarker_drivers[:3]
            scope = ["modality_breakdown", "shap_attributions", "visual_xai"]
            return AssistantChatResponse(
                report_id=ctx.report_id,
                question=q_clean,
                answer=ans,
                supporting_evidence=supporting,
                context_scope=scope,
                safety_notice=MEDICAL_SAFETY_NOTICE,
            )

        # Intent 3: Counter-evidence ("Why not benign / low risk / opposite?")
        if any(k in q_low for k in ("opposite", "why not", "benign", "low risk", "t1", "false positive", "alternative")):
            ans = f"{report.clinical_reasoning.counter_evidence_title} {report.clinical_reasoning.counter_evidence_explanation}"
            supporting = [dom, f"Calibrated Probability: {ctx.confidence * 100:.1f}%"] + ev.top_biomarker_drivers[:2]
            scope = ["counter_evidence", "shap_attributions"]
            return AssistantChatResponse(
                report_id=ctx.report_id,
                question=q_clean,
                answer=ans,
                supporting_evidence=supporting,
                context_scope=scope,
                safety_notice=MEDICAL_SAFETY_NOTICE,
            )

        # Intent 4: Confidence, reliability, uncertainty, why confidence high/low?
        if any(k in q_low for k in ("confidence", "uncertain", "reliab", "stability", "trust", "tier", "grade", "escalat")):
            ans = (
                f"Model reliability is Grade {conf.overall_reliability_grade} ({conf.model_stability} stability): "
                f"calibrated probability is {ctx.confidence * 100:.1f}% with {ctx.agreement_pct:.0f}% agreement across "
                f"20 Monte Carlo dropout passes (σ = {ctx.uncertainty:.4f}) and {conf.data_completeness_pct:.0f}% data "
                f"completeness ({len(ctx.modalities_used)}/7 modalities present). "
                + (
                    f"Missing inputs ({', '.join(miss.missing_modalities[:3])}) limit cross-modal corroboration."
                    if miss.missing_modalities
                    else "All 7 modality slots contributed."
                )
            )
            supporting = [
                f"Reliability Grade: {conf.overall_reliability_grade}",
                f"MC Stability: {conf.model_stability} (σ = {ctx.uncertainty:.4f})",
                f"Data Completeness: {len(ctx.modalities_used)}/7 ({conf.data_completeness_pct:.0f}%)",
            ]
            scope = ["calibration_uncertainty", "mc_dropout", "data_completeness"]
            return AssistantChatResponse(
                report_id=ctx.report_id,
                question=q_clean,
                answer=ans,
                supporting_evidence=supporting,
                context_scope=scope,
                safety_notice=MEDICAL_SAFETY_NOTICE,
            )

        # Intent 5: Missing data / what additional info improves confidence?
        if any(k in q_low for k in ("additional", "improve", "missing", "what else", "need", "recommend", "next", "review")):
            ans = (
                f"{miss.summary_recommendation} "
                + (" ".join(miss.recommended_additions[:2]) if miss.recommended_additions else "")
                + f" Clinician action summary: {ctx.recommended_next_step}"
            ).strip()
            supporting = miss.recommended_additions + report.review_points[:2]
            scope = ["missing_information", "review_points"]
            return AssistantChatResponse(
                report_id=ctx.report_id,
                question=q_clean,
                answer=ans,
                supporting_evidence=supporting,
                context_scope=scope,
                safety_notice=MEDICAL_SAFETY_NOTICE,
            )

        # Default Intent ("Why is this prediction high risk / explain this case")
        top_shaps = f" Leading biomarker shifts include {', '.join(ev.top_biomarker_drivers[:3])}." if ev.top_biomarker_drivers else ""
        top_vis = f" Visual imaging evidence: {'; '.join(ev.visual_xai_summary[:2])}." if ev.visual_xai_summary else ""
        ans = (
            f"MammoSense predicted {ctx.prediction} ({report.prediction_summary.risk_level}, "
            f"{ctx.confidence * 100:.1f}% calibrated probability) primarily driven by {dom} across "
            f"{len(ctx.modalities_used)} active modality input(s).{top_vis}{top_shaps} "
            f"Reliability is Grade {conf.overall_reliability_grade} ({conf.model_stability} stability, σ = {ctx.uncertainty:.4f})."
        )
        supporting = (
            [f"{f.display_name}: {f.influence_pct:.1f}%" for f in factors[:3]]
            + ev.top_biomarker_drivers[:2]
            + [f"Grade {conf.overall_reliability_grade} ({conf.model_stability})"]
        )
        return AssistantChatResponse(
            report_id=ctx.report_id,
            question=q_clean,
            answer=ans,
            supporting_evidence=supporting,
            context_scope=["prediction_summary", "modality_breakdown", "xai_evidence"],
            safety_notice=MEDICAL_SAFETY_NOTICE,
        )
