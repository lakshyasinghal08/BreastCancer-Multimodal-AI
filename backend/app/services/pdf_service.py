"""Professional clinical PDF report generator backed purely by persisted DiagnosticReport data."""

from __future__ import annotations

import io
import textwrap
from datetime import datetime, timezone
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from ..database.models import DiagnosticReport

_MODALITY_LABELS: Dict[str, str] = {
    "mammography": "Mammography (CBIS-DDSM)",
    "ultrasound": "Ultrasound (BUSI)",
    "histopathology": "Histopathology (IDC / TCGA SVS)",
    "mri": "Breast MRI (TCGA)",
    "clinical": "Clinical Biomarkers (WBCD-30)",
    "ehr": "EHR Clinical Record",
    "rna_cnv": "Genomic RNA_CNV (PCA-16)",
}


def _wrap(text: str, width: int = 88) -> str:
    return "\n".join(textwrap.wrap(text.strip(), width=width)) if text else "—"


def generate_clinical_report_pdf(
    *,
    report: DiagnosticReport,
    patient_identifier: str,
    task_type: str,
    case_status: str,
) -> bytes:
    """Render a clean multi-section clinical PDF document in memory and return PDF bytes."""
    summary: Dict[str, Any] = report.result_summary or {}
    risk_band = str(summary.get("triage_risk_band") or report.prediction)
    rationale = str(summary.get("triage_rationale") or "")
    next_step = str(summary.get("recommended_next_step") or "Confirm findings with certified oncology specialist.")
    disclaimer = str(
        summary.get("disclaimer")
        or "Research decision-support prototype only — not a replacement for certified radiologists or pathologists."
    )

    breakdown: List[Dict[str, Any]] = list(summary.get("modality_breakdown") or [])
    tabular_bundles: List[Dict[str, Any]] = list(summary.get("tabular_attributions") or [])
    used_labels = [_MODALITY_LABELS.get(m, m) for m in report.modalities_used]
    missing_labels = [_MODALITY_LABELS.get(m, m) for m in report.missing_modalities]

    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69), dpi=150)  # A4 portrait
        fig.patch.set_facecolor("#ffffff")

        # Top clinical banner
        ax_top = fig.add_axes((0.06, 0.87, 0.88, 0.09))
        ax_top.axis("off")
        ax_top.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor="#0f172a", edgecolor="none"))
        ax_top.text(0.03, 0.64, "MammoSense — Clinical Decision Support Report", color="#ffffff", fontsize=14, fontweight="bold", va="center")
        ax_top.text(
            0.03,
            0.28,
            f"Patient: {patient_identifier}   |   Case: {report.case_id[:12]}   |   Report: {report.id[:12]}   |   Status: {case_status.upper()}",
            color="#cbd5e1",
            fontsize=8.5,
            va="center",
        )

        # Section 1: Case & Prediction Summary
        ax_sum = fig.add_axes((0.06, 0.64, 0.88, 0.21))
        ax_sum.axis("off")
        ax_sum.text(0.0, 0.94, "1. Clinical Prediction, Confidence & Triage Summary", fontsize=11, fontweight="bold", color="#0f172a", va="top")

        lines = [
            f"Task Type: {task_type}     |     Model Version: {report.model_version}",
            f"Predicted Outcome: {report.prediction}     |     Risk Category: {risk_band}",
            f"Calibrated Confidence: {report.confidence * 100:.1f}%     |     MC Dropout Uncertainty (std): {report.uncertainty:.4f} ({report.agreement_pct:.1f}% agreement)",
            f"Clinical Triage Tier: {report.triage_tier}     |     Inference Latency: {report.latency_ms:.1f} ms",
            f"Timestamp (UTC): {report.created_at}     |     Generated PDF: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
            "",
            f"Available Modalities ({len(used_labels)}): {', '.join(used_labels) if used_labels else 'None'}",
            f"Missing / Masked Modalities ({len(missing_labels)}): {', '.join(missing_labels) if missing_labels else 'None'}",
            "",
            f"Interpretation: {_wrap(rationale, 96)}",
            f"Recommended Next Step: {_wrap(next_step, 96)}",
        ]
        ax_sum.text(0.01, 0.80, "\n".join(lines), fontsize=8.3, color="#1e293b", va="top", linespacing=1.42)

        # Section 2: Modality Attention Weight Chart
        ax_bar = fig.add_axes((0.30, 0.41, 0.62, 0.19))
        if breakdown:
            names = [str(item.get("display_name") or item.get("modality_key")) for item in breakdown][::-1]
            pcts = [float(item.get("influence_pct") or 0.0) for item in breakdown][::-1]
            present_flags = [bool(item.get("present")) for item in breakdown][::-1]
            colors = ["#0f172a" if p else "#e2e8f0" for p in present_flags]
            ax_bar.barh(names, pcts, color=colors, height=0.62)
            for idx, (val, pres) in enumerate(zip(pcts, present_flags)):
                lbl = f"{val:.1f}%" if pres else "0.0% (Missing / Masked)"
                ax_bar.text(min(val + 1.5, 92.0), idx, lbl, va="center", fontsize=7.5, color="#334155")
        ax_bar.set_xlim(0, 108)
        ax_bar.set_xlabel("Decision Attention Influence (%)", fontsize=8, color="#475569")
        ax_bar.set_title("2. Missing-Modality Resilience & Attention Weights (Missing = 0% Exactly)", fontsize=10, fontweight="bold", color="#0f172a", loc="left", pad=8)
        ax_bar.tick_params(axis="both", labelsize=7.5)
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)

        # Section 3: Explainability Summary (SHAP Drivers & Visual XAI Status)
        ax_xai = fig.add_axes((0.06, 0.17, 0.88, 0.21))
        ax_xai.axis("off")
        ax_xai.text(0.0, 0.96, "3. Explainability Summary (Feature & Visual Evidence)", fontsize=11, fontweight="bold", color="#0f172a", va="top")

        xai_lines: List[str] = []
        if breakdown:
            active_sorted = sorted([b for b in breakdown if b.get("present")], key=lambda x: -float(x.get("influence_pct", 0)))
            if active_sorted:
                dom = active_sorted[0]
                xai_lines.append(
                    f"Dominant Decision Modality: {dom.get('display_name')} ({float(dom.get('influence_pct', 0)):.1f}% attention weight)."
                )
        vis_mods = list(summary.get("visual_xai_modalities") or [])
        if vis_mods:
            v_desc = ", ".join(
                f"{v.get('display_name')} ({float(v.get('predicted_modality_prob', 0)) * 100:.1f}%)" for v in vis_mods
            )
            xai_lines.append(f"Visual Grad-CAM / Grad-CAM++ Modalities Evaluated in Session: {v_desc}.")
            xai_lines.append("Privacy Note: Raw diagnostic images & overlay rasters are excluded from persistent SQLite storage.")

        if tabular_bundles:
            for tb in tabular_bundles[:2]:
                top_feats = list(tb.get("top_features") or [])[:5]
                feat_str = ", ".join(
                    f"{f.get('feature_name')}={f.get('feature_value')} (SHAP {float(f.get('shap_value', 0)):+.3f})"
                    for f in top_feats
                )
                xai_lines.append(f"{tb.get('display_name')} Top Drivers: {feat_str}")
        else:
            xai_lines.append("No tabular biomarker/EHR/genomic SHAP drivers recorded for this subset.")

        ax_xai.text(0.01, 0.80, "\n".join(_wrap(ln, 96) for ln in xai_lines), fontsize=8.0, color="#1e293b", va="top", linespacing=1.38)

        # Section 4: Clinical Safety & Medical Disclaimer Box
        ax_safe = fig.add_axes((0.06, 0.04, 0.88, 0.11))
        ax_safe.axis("off")
        ax_safe.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor="#fff1f2", edgecolor="#fecdd3", linewidth=1.0))
        ax_safe.text(0.02, 0.82, "Clinical Safety Layer & Limitations", fontsize=9.2, fontweight="bold", color="#9f1239", va="top")
        safety_body = (
            f"{disclaimer} Human verification by a board-certified radiologist, pathologist, or multidisciplinary tumor board is mandatory. "
            "Model & Dataset Limitations: Multi-modality pairing originates from N=122 TCGA-BRCA cases (2-4 overlapping exams); high-dimensional RNA_CNV noise is mitigated via fold-isolated PCA(16)."
        )
        ax_safe.text(0.02, 0.62, _wrap(safety_body, 102), fontsize=7.6, color="#881337", va="top", linespacing=1.32)

        pdf.savefig(fig)
        plt.close(fig)

    buf.seek(0)
    return buf.read()
