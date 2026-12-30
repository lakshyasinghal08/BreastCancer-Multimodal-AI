"""Publication-quality two-page clinical PDF report generator backed purely by persisted DiagnosticReport data."""

from __future__ import annotations

import gc
import io
import textwrap
from datetime import datetime, timezone
from typing import Any, Dict, List

from ..core.startup import ensure_ephemeral_runtime_dirs
from ..database.models import DiagnosticReport


def _load_matplotlib():
    ensure_ephemeral_runtime_dirs()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Rectangle
    from matplotlib.transforms import Bbox

    return plt, PdfPages, Bbox, Rectangle

_MODALITY_LABELS: Dict[str, str] = {
    "mammography": "Mammography (CBIS-DDSM)",
    "ultrasound": "Ultrasound (BUSI)",
    "histopathology": "Histopathology (IDC / TCGA SVS)",
    "mri": "Breast MRI (TCGA)",
    "clinical": "Clinical Biomarkers (WBCD-30)",
    "ehr": "EHR Clinical Record",
    "rna_cnv": "Genomic RNA_CNV (PCA-16)",
}


def _wrap(text: str, width: int = 92) -> str:
    return "\n".join(textwrap.wrap(text.strip(), width=width)) if text else "—"


def _draw_header_footer(
    fig: Any,
    *,
    patient_identifier: str,
    report: DiagnosticReport,
    page_num: int,
    total_pages: int,
    is_demo: bool = False,
) -> None:
    plt, _, _, Rectangle = _load_matplotlib()
    ax_top = fig.add_axes((0.05, 0.905, 0.90, 0.072))
    ax_top.axis("off")
    ax_top.add_patch(Rectangle((0, 0), 1, 1, facecolor="#0f172a", edgecolor="none"))
    title_txt = (
        "MammoSense — Synthetic Demo Evaluation Report"
        if is_demo
        else "MammoSense — Clinical Decision Support Report"
    )
    ax_top.text(0.025, 0.65, title_txt, color="#ffffff", fontsize=13.5, fontweight="bold", va="center")
    ax_top.text(
        0.025,
        0.26,
        f"Patient: {patient_identifier}   |   Case ID: {report.case_id[:12]}   |   Report ID: {report.id[:12]}   |   Model: {report.model_version}",
        color="#cbd5e1",
        fontsize=7.8,
        va="center",
    )

    if is_demo:
        ax_demo = fig.add_axes((0.05, 0.882, 0.90, 0.020))
        ax_demo.axis("off")
        ax_demo.add_patch(Rectangle((0, 0), 1, 1, facecolor="#fef3c7", edgecolor="#f59e0b", linewidth=0.8))
        ax_demo.text(
            0.50,
            0.50,
            "SYNTHETIC DEMO DATA — NOT FOR CLINICAL USE (PUBLIC SHOWCASE EVALUATION REPORT)",
            color="#92400e",
            fontsize=8.2,
            fontweight="bold",
            ha="center",
            va="center",
        )

    ax_foot = fig.add_axes((0.05, 0.015, 0.90, 0.03))
    ax_foot.axis("off")
    ax_foot.plot([0, 1], [0.85, 0.85], color="#e2e8f0", linewidth=0.8)
    foot_left = (
        "MammoSense CDSS · Synthetic Demo Data - Not For Clinical Use · Excluded from Real Patient Records"
        if is_demo
        else "MammoSense CDSS · Missing-Modality-Resilient Breast Cancer AI · Privacy-Safe Audit Summary"
    )
    ax_foot.text(0.0, 0.35, foot_left, fontsize=7.2, color="#64748b", va="center")
    ax_foot.text(1.0, 0.35, f"Page {page_num} of {total_pages}", fontsize=7.4, fontweight="bold", color="#334155", ha="right", va="center")


def generate_clinical_report_pdf(
    *,
    report: DiagnosticReport,
    patient_identifier: str,
    task_type: str,
    case_status: str,
    is_demo: bool = False,
) -> bytes:
    """Render a publication-grade 2-page A4 clinical PDF report in memory (never embeds raw scans)."""
    plt, PdfPages, Bbox, Rectangle = _load_matplotlib()
    summary: Dict[str, Any] = report.result_summary or {}
    risk_band = str(summary.get("triage_risk_band") or report.prediction)
    rationale = str(summary.get("triage_rationale") or "")
    next_step = str(summary.get("recommended_next_step") or "Confirm findings with a certified oncology specialist.")
    disclaimer = str(
        summary.get("disclaimer")
        or "Research decision-support prototype only — not a replacement for certified radiologists or pathologists."
    )
    temperature_used = summary.get("temperature_used", 1.0)
    pred_entropy = summary.get("predictive_entropy")
    mut_info = summary.get("mutual_information")

    breakdown: List[Dict[str, Any]] = list(summary.get("modality_breakdown") or [])
    tabular_bundles: List[Dict[str, Any]] = list(summary.get("tabular_attributions") or [])
    used_labels = [_MODALITY_LABELS.get(m, m) for m in report.modalities_used]
    missing_labels = [_MODALITY_LABELS.get(m, m) for m in report.missing_modalities]
    generated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        # ======================= PAGE 1: EXECUTIVE SUMMARY & MISSING MODALITY =======================
        fig1 = plt.figure(figsize=(8.27, 11.69), dpi=150)
        fig1.patch.set_facecolor("#ffffff")
        _draw_header_footer(fig1, patient_identifier=patient_identifier, report=report, page_num=1, total_pages=2, is_demo=is_demo)

        # Case & Outcome KPI Table Grid
        ax_meta = fig1.add_axes((0.05, 0.72, 0.90, 0.16))
        ax_meta.axis("off")
        ax_meta.text(0.0, 0.96, "1. Patient Case Metadata & Diagnostic Prediction", fontsize=10.8, fontweight="bold", color="#0f172a", va="top")
        meta_rows = [
            ["Patient Identifier", patient_identifier, "Clinical Task", task_type.upper()],
            ["Case ID / Status", f"{report.case_id[:12]} ({case_status})", "Report Timestamp", report.created_at[:19].replace("T", " ") + " UTC"],
            ["Predicted Outcome", report.prediction, "Risk Category", risk_band],
            ["Clinical Triage Tier", report.triage_tier, "Inference Latency", f"{report.latency_ms:.1f} ms"],
        ]
        tbl1 = ax_meta.table(cellText=meta_rows, cellLoc="left", loc="lower center", bbox=Bbox.from_bounds(0.0, 0.0, 1.0, 0.76))
        tbl1.auto_set_font_size(False)
        tbl1.set_fontsize(7.8)
        for (_r, c), cell in tbl1.get_celld().items():
            cell.set_edgecolor("#e2e8f0")
            if c in (0, 2):
                cell.set_facecolor("#f8fafc")
                cell.set_text_props(weight="bold", color="#334155")
            else:
                cell.set_facecolor("#ffffff")
                cell.set_text_props(color="#0f172a")

        # Confidence & Uncertainty Summary Box
        ax_conf = fig1.add_axes((0.05, 0.50, 0.90, 0.195))
        ax_conf.axis("off")
        ax_conf.text(0.0, 0.96, "2. Calibration Confidence & MC Dropout Uncertainty", fontsize=10.8, fontweight="bold", color="#0f172a", va="top")
        conf_rows = [
            ["Calibrated Likelihood", f"{report.confidence * 100:.1f}%", "MC Passes Agreement", f"{report.agreement_pct:.1f}%"],
            ["MC Dropout Uncertainty (std)", f"{report.uncertainty:.4f}", "Temperature Scaling (T)", f"{float(temperature_used):.3f}"],
            [
                "Predictive Entropy / Epistemic MI",
                f"{float(pred_entropy):.4f} / {float(mut_info):.4f}" if pred_entropy is not None and mut_info is not None else "N/A",
                "PDF Exported",
                generated_utc,
            ],
        ]
        tbl2 = ax_conf.table(cellText=conf_rows, cellLoc="left", loc="center", bbox=Bbox.from_bounds(0.0, 0.36, 1.0, 0.44))
        tbl2.auto_set_font_size(False)
        tbl2.set_fontsize(7.8)
        for (_, c), cell in tbl2.get_celld().items():
            cell.set_edgecolor("#e2e8f0")
            cell.set_facecolor("#f8fafc" if c in (0, 2) else "#ffffff")
            if c in (0, 2):
                cell.set_text_props(weight="bold", color="#334155")
        ax_conf.text(0.0, 0.28, f"Clinical Rationale: {_wrap(rationale, 102)}", fontsize=8.0, color="#1e293b", va="top")
        ax_conf.text(0.0, 0.11, f"Next Step: {_wrap(next_step, 102)}", fontsize=8.0, fontweight="bold", color="#1e3a8a", va="top")

        # Section 3: Missing-Modality Intelligence & Attention Bar Chart
        ax_miss = fig1.add_axes((0.05, 0.39, 0.90, 0.09))
        ax_miss.axis("off")
        ax_miss.text(0.0, 0.95, "3. Missing-Modality Summary & Adaptive Attention Allocation", fontsize=10.8, fontweight="bold", color="#0f172a", va="top")
        ax_miss.text(
            0.0,
            0.60,
            f"Available Modalities ({len(used_labels)}): {', '.join(used_labels) if used_labels else 'None'}\n"
            f"Missing / Ignored Modalities ({len(missing_labels)}): {', '.join(missing_labels) if missing_labels else 'None'} (strictly masked to 0.00% weight)",
            fontsize=8.0,
            color="#334155",
            va="top",
            linespacing=1.45,
        )

        ax_bar = fig1.add_axes((0.30, 0.08, 0.63, 0.29))
        if breakdown:
            names = [str(item.get("display_name") or item.get("modality_key")) for item in breakdown][::-1]
            pcts = [float(item.get("influence_pct") or 0.0) for item in breakdown][::-1]
            present_flags = [bool(item.get("present")) for item in breakdown][::-1]
            colors = ["#0f172a" if p else "#e2e8f0" for p in present_flags]
            ax_bar.barh(names, pcts, color=colors, height=0.6)
            for idx, (val, pres) in enumerate(zip(pcts, present_flags, strict=True)):
                lbl = f"{val:.1f}%" if pres else "0.0% (Missing / Masked)"
                ax_bar.text(min(val + 1.5, 92.0), idx, lbl, va="center", fontsize=7.6, color="#334155")
        ax_bar.set_xlim(0, 110)
        ax_bar.set_xlabel("Gated Decision Weight (%)", fontsize=8.2, color="#475569")
        ax_bar.tick_params(axis="both", labelsize=7.6)
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)

        pdf.savefig(fig1)
        plt.close(fig1)

        # ======================= PAGE 2: EXPLAINABILITY, GOVERNANCE & DISCLAIMERS =======================
        fig2 = plt.figure(figsize=(8.27, 11.69), dpi=150)
        fig2.patch.set_facecolor("#ffffff")
        _draw_header_footer(fig2, patient_identifier=patient_identifier, report=report, page_num=2, total_pages=2, is_demo=is_demo)

        ax_xai_hdr = fig2.add_axes((0.05, 0.78, 0.90, 0.095))
        ax_xai_hdr.axis("off")
        ax_xai_hdr.text(0.0, 0.95, "4. Explainable AI (XAI) Reasoning Summary", fontsize=11, fontweight="bold", color="#0f172a", va="top")

        narrative: List[str] = []
        if breakdown:
            active_sorted = sorted([b for b in breakdown if b.get("present")], key=lambda x: -float(x.get("influence_pct", 0)))
            if active_sorted:
                dom = active_sorted[0]
                narrative.append(f"Primary Decision Driver: {dom.get('display_name')} contributed {float(dom.get('influence_pct', 0)):.1f}% attention influence.")
        vis_mods = list(summary.get("visual_xai_modalities") or [])
        if vis_mods:
            v_desc = ", ".join(f"{v.get('display_name')} ({float(v.get('predicted_modality_prob', 0)) * 100:.1f}%)" for v in vis_mods)
            narrative.append(f"Spatial Grad-CAM / Grad-CAM++ Modalities Evaluated: {v_desc}.")
        narrative.append("Privacy Standard: Raw uploaded diagnostic scans and pixel heatmaps are strictly omitted from persistent database and PDF archives.")
        ax_xai_hdr.text(0.0, 0.65, "\n".join(_wrap(ln, 102) for ln in narrative), fontsize=8.1, color="#1e293b", va="top", linespacing=1.4)

        # SHAP Feature Drivers Table
        ax_shap = fig2.add_axes((0.05, 0.36, 0.90, 0.39))
        ax_shap.axis("off")
        ax_shap.text(0.0, 0.97, "5. Tabular / Clinical / Genomic SHAP Attribution Drivers", fontsize=10.5, fontweight="bold", color="#0f172a", va="top")
        shap_rows: List[List[str]] = []
        for tb in tabular_bundles:
            mod_title = str(tb.get("display_name") or tb.get("modality_key"))
            for feat in list(tb.get("top_features") or [])[:6]:
                sv = float(feat.get("shap_value") or 0.0)
                shap_rows.append([
                    mod_title,
                    str(feat.get("feature_name")),
                    str(feat.get("feature_value")),
                    f"{sv:+.4f}",
                    "Raises risk score" if sv >= 0 else "Lowers risk score",
                ])
        if shap_rows:
            tbl3 = ax_shap.table(
                cellText=shap_rows[:12],
                colLabels=["Modality", "Feature", "Observed Value", "SHAP Shift", "Clinical Direction"],
                cellLoc="left",
                loc="upper center",
                bbox=Bbox.from_bounds(0.0, 0.04, 1.0, 0.85),
            )
            tbl3.auto_set_font_size(False)
            tbl3.set_fontsize(7.4)
            for (r, _c), cell in tbl3.get_celld().items():
                cell.set_edgecolor("#e2e8f0")
                if r == 0:
                    cell.set_facecolor("#0f172a")
                    cell.set_text_props(weight="bold", color="#ffffff")
                else:
                    cell.set_facecolor("#ffffff" if r % 2 == 1 else "#f8fafc")
                    cell.set_text_props(color="#1e293b")
        else:
            ax_shap.text(0.0, 0.82, "No tabular biomarker, EHR, or RNA_CNV records were supplied for this evaluation.", fontsize=8.4, color="#64748b", va="top")

        # Governance & Clinical / Research Disclaimers Box
        ax_safe = fig2.add_axes((0.05, 0.07, 0.90, 0.25))
        ax_safe.axis("off")
        ax_safe.add_patch(Rectangle((0, 0), 1, 1, facecolor="#fff1f2", edgecolor="#fecdd3", linewidth=1.0))
        ax_safe.text(0.025, 0.90, "6. Clinical Safety Governance & Research Limitations Disclaimer", fontsize=10, fontweight="bold", color="#9f1239", va="top")
        gov_lines = [
            f"Clinical Disclaimer: {disclaimer}",
            "Human Verification Requirement: Mandatory sign-off by a board-certified radiologist, pathologist, or multidisciplinary tumor board prior to any diagnostic or therapeutic action.",
            "Research & Dataset Limitations: Multi-modality pairing reflects N=122 paired TCGA-BRCA cases (2-4 overlapping exams); public screening cohorts (CBIS-DDSM, BUSI, IDC, WBCD, GSE45827) remain decoupled at the patient level.",
            "Model Architecture Governance: Core fusion runs on detached Unified7ModalityFusionNet (85,638 fusion params; GSE45827 14.11M probe encoder excluded from paired runtime fusion) with fold-isolated PCA(16).",
        ]
        ax_safe.text(0.025, 0.75, "\n\n".join(_wrap(ln, 102) for ln in gov_lines), fontsize=7.6, color="#4c0519", va="top", linespacing=1.32)

        pdf.savefig(fig2)
        plt.close(fig2)

    plt.close("all")
    gc.collect()
    buf.seek(0)
    return buf.read()
