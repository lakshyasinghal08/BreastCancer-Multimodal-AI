"""Live multimodal inference, XAI, calibration, triage & case-history persistence endpoint."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from ...auth import get_optional_current_user
from ...core.exceptions import MammoSenseAPIError, PayloadValidationError, ResourceNotFoundError
from ...core.logging import get_logger
from ...database.models import CaseRepository, PatientRepository, ReportRepository, User
from ...database.session import get_db
from ...schemas import PredictResponse
from ...services.audit_service import AuditService
from ...services.inference_service import CDSSInferenceService
from ...services.organization_service import OrganizationService
from ...services.permission_service import PermissionService
from ...services.workflow_service import WorkflowService
from ..deps import get_cdss_service

logger = get_logger("mammosense.inference.route")
router = APIRouter(tags=["Inference"])

MODEL_VERSION_LABEL = "Unified7ModalityFusionNet (final_proposed_7mod.pt)"


def _build_privacy_safe_report_summary(
    result: PredictResponse, snapshot: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """Build persisted clinical & XAI JSON excluding raw image bytes for patient privacy."""
    return {
        "task_type": result.task_type,
        "predicted_class": result.predicted_class,
        "predicted_label": result.predicted_label,
        "raw_logits": result.raw_logits,
        "raw_probability": result.raw_probability,
        "calibrated_probability": result.calibrated_probability,
        "temperature_used": result.temperature_used,
        "mc_mean_probability": result.mc_mean_probability,
        "mc_std": result.mc_std,
        "mc_variance": result.mc_variance,
        "predictive_entropy": result.predictive_entropy,
        "mutual_information": result.mutual_information,
        "mc_passes": result.mc_passes,
        "agreement_pct": result.agreement_pct,
        "confidence_level": result.confidence_level,
        "confidence_headline": result.confidence_headline,
        "triage_tier": result.triage_tier,
        "triage_code": result.triage_code,
        "triage_action_headline": result.triage_action_headline,
        "triage_risk_band": result.triage_risk_band,
        "triage_rationale": result.triage_rationale,
        "recommended_next_step": result.recommended_next_step,
        "active_modality_count": result.active_modality_count,
        "availability_mask": result.availability_mask,
        "modality_breakdown": [m.model_dump() for m in result.modality_breakdown],
        "tabular_attributions": [tb.model_dump() for tb in result.tabular_attributions],
        "visual_xai_modalities": [
            {
                "modality_key": g.modality_key,
                "display_name": g.display_name,
                "predicted_modality_prob": g.predicted_modality_prob,
                "target_class_index": g.target_class_index,
            }
            for g in result.gradcam_overlays
        ],
        "disclaimer": result.disclaimer,
        "simulation_snapshot": snapshot,
    }


@router.post("/predict", response_model=PredictResponse)
async def predict(
    request: Request,
    task_type: str = Form("diagnosis"),
    case_id: Optional[str] = Form(None),
    patient_identifier: Optional[str] = Form(None),
    demo_mode: bool = Form(False),
    mammography_file: Optional[UploadFile] = File(None),
    ultrasound_file: Optional[UploadFile] = File(None),
    histopathology_file: Optional[UploadFile] = File(None),
    mri_file: Optional[UploadFile] = File(None),
    clinical_data: Optional[str] = Form(None),
    ehr_data: Optional[str] = Form(None),
    rna_cnv_data: Optional[str] = Form(None),
    service: CDSSInferenceService = Depends(get_cdss_service),
    current_user: Optional[User] = Depends(get_optional_current_user),
    db: sqlite3.Connection = Depends(get_db),
) -> PredictResponse:
    """Run live missing-modality-resilient inference and persist report history when authenticated."""
    if current_user is not None:
        PermissionService.require_permission(db, current_user.role, "RUN_PREDICTION")
    target_case_id: Optional[str] = case_id.strip() if case_id and case_id.strip() else None
    if target_case_id is not None:
        if current_user is None:
            raise MammoSenseAPIError(
                detail="Authentication is required to link inference to a saved patient case.",
                status_code=401,
                error_code="AUTH_REQUIRED",
            )
        found = CaseRepository.get_by_id(db, target_case_id)
        if found is None:
            raise ResourceNotFoundError(f"Clinical case {target_case_id!r} not found.", error_code="CASE_NOT_FOUND")
        OrganizationService.assert_org_access(current_user, found["case"].organization_id)
        role_low = current_user.role.lower()
        if (
            found["case"].created_by != current_user.id
            and found["case"].assigned_doctor_id != current_user.id
            and found["case"].assigned_radiologist_id != current_user.id
            and role_low not in {"super_admin", "org_admin", "admin"}
        ):
            raise MammoSenseAPIError(
                detail="You do not have permission to attach reports to this clinical case.",
                status_code=403,
                error_code="CASE_ACCESS_DENIED",
            )

    image_bytes: Dict[str, Tuple[str, bytes]] = {}
    for mod_key, up_file in (
        ("mammography", mammography_file),
        ("ultrasound", ultrasound_file),
        ("histopathology", histopathology_file),
        ("mri", mri_file),
    ):
        if up_file is not None and up_file.filename:
            raw = await up_file.read()
            if len(raw) > 0:
                image_bytes[mod_key] = (up_file.filename, raw)

    tabular_texts: Dict[str, Optional[str]] = {
        "clinical": clinical_data.strip() if clinical_data and clinical_data.strip() else None,
        "ehr": ehr_data.strip() if ehr_data and ehr_data.strip() else None,
        "rna_cnv": rna_cnv_data.strip() if rna_cnv_data and rna_cnv_data.strip() else None,
    }

    if not image_bytes and not any(tabular_texts.values()):
        raise PayloadValidationError(
            "At least one modality image file or tabular payload must be provided.",
            status_code=400,
            error_code="EMPTY_SUBMISSION",
        )

    result, snapshot = await run_in_threadpool(
        service.predict_with_snapshot,
        image_bytes=image_bytes,
        tabular_texts=tabular_texts,
        task_type=task_type,
    )
    request.state.model_time_ms = result.inference_latency_ms
    used_modalities = [m.modality_key for m in result.modality_breakdown if m.present]
    missing_modalities = [m.modality_key for m in result.modality_breakdown if not m.present]
    result.missing_modalities = missing_modalities
    result.model_version = MODEL_VERSION_LABEL

    if current_user is not None and not demo_mode:
        if target_case_id is None:
            ident = (
                patient_identifier.strip()
                if patient_identifier and patient_identifier.strip()
                else f"SESSION-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
            )
            patient = PatientRepository.get_or_create(
                db,
                patient_identifier=ident,
                created_by=current_user.id,
                organization_id=current_user.organization_id,
                department_id=current_user.department_id,
                assigned_doctor_id=current_user.id,
            )
            created_case = CaseRepository.create(
                db,
                patient_id=patient.id,
                created_by=current_user.id,
                task_type=result.task_type,
                available_modalities=used_modalities,
                status="analyzed",
                organization_id=current_user.organization_id,
                department_id=current_user.department_id,
                assigned_doctor_id=current_user.id,
                workflow_stage="AI_COMPLETED",
            )
            target_case_id = created_case.id
            target_org_id = created_case.organization_id
        else:
            CaseRepository.mark_analyzed(
                db,
                case_id=target_case_id,
                available_modalities=used_modalities,
            )
            target_org_id = current_user.organization_id

        saved_report = ReportRepository.create(
            db,
            case_id=target_case_id,
            user_id=current_user.id,
            organization_id=target_org_id,
            modalities_used=used_modalities,
            missing_modalities=missing_modalities,
            prediction=result.predicted_class,
            predicted_label=result.predicted_label,
            confidence=result.calibrated_probability,
            uncertainty=result.mc_std,
            triage_tier=result.triage_tier,
            agreement_pct=result.agreement_pct,
            model_version=MODEL_VERSION_LABEL,
            latency_ms=result.inference_latency_ms,
            result_summary=_build_privacy_safe_report_summary(result, snapshot=snapshot),
        )
        WorkflowService.record_timeline_event(
            db,
            case_id=target_case_id,
            organization_id=target_org_id,
            actor_id=current_user.id,
            event_type="AI_COMPLETED",
            title=f"AI Analysis Completed ({result.predicted_class})",
            description=f"{len(used_modalities)} modalities analyzed; calibrated risk {result.calibrated_probability * 100:.1f}% ({result.triage_tier}).",
            metadata={"report_id": saved_report.id, "modalities": used_modalities},
        )
        AuditService.record_event(
            db,
            organization_id=target_org_id,
            user_id=current_user.id,
            user_email=current_user.email,
            user_role=current_user.role,
            action="PREDICTION_GENERATED",
            resource_type="report",
            resource_id=saved_report.id,
            ip_address=(
                request.headers.get("x-forwarded-for", "").split(",")[0].strip()
                or (request.client.host if request.client else "unknown")
            ),
            detail={"case_id": target_case_id, "prediction": result.predicted_class},
        )
        result.case_id = target_case_id
        result.report_id = saved_report.id
        logger.info(
            "Saved diagnostic report_id=%s case_id=%s user_id=%s modalities=%s missing=%s",
            saved_report.id,
            target_case_id,
            current_user.id,
            used_modalities,
            missing_modalities,
        )

    return result
