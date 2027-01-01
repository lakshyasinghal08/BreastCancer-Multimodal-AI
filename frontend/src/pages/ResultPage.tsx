import { useCallback, useEffect, useState } from "react";
import { Link, useLocation, useParams, useSearchParams } from "react-router-dom";
import { CalibrationUncertaintyPanel } from "../components/CalibrationUncertaintyPanel";
import { ClinicalSafetyBanner } from "../components/ClinicalSafetyBanner";
import { ClinicalAssistantPanel } from "../components/clinical-assistant";
import { PageSkeleton, RetryableError } from "../components/ErrorBoundary";
import { MissingModalityPanel } from "../components/MissingModalityPanel";
import { useToast } from "../hooks/useToast";
import {
  downloadDemoReportPdf,
  downloadReportPdf,
  fetchDemoCase,
  fetchDemoReport,
  getReportDetail,
  updateCase,
} from "../services/api";
import type { DemoSessionState, DiagnosticReportDetail, PredictResponse } from "../types";
import { clearDemoSession, loadDemoSession, saveDemoSession } from "../utils/demoSession";
import { formatModalityLabel } from "../utils/validators";

export function ResultPage() {
  const { reportId } = useParams<{ reportId: string }>();
  const { showToast } = useToast();
  const location = useLocation();
  const [searchParams] = useSearchParams();
  const demoCaseParam = searchParams.get("demoCase");
  const isDemoRoute = location.pathname === "/results/demo" || reportId === "demo";

  const handleResetDemo = () => {
    clearDemoSession();
    setDemoSession(null);
    showToast("Demo session cleared.", "info");
  };

  const liveState =
    (location.state as {
      liveResult?: PredictResponse;
      patientIdentifier?: string;
      demoSession?: DemoSessionState;
    } | null) ?? null;

  const [demoSession, setDemoSession] = useState<DemoSessionState | null>(
    () => liveState?.demoSession ?? (isDemoRoute ? loadDemoSession() : null)
  );
  const [report, setReport] = useState<DiagnosticReportDetail | null>(null);
  const [loading, setLoading] = useState(!isDemoRoute);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [showTechnical, setShowTechnical] = useState(false);
  const [markingReviewed, setMarkingReviewed] = useState(false);
  const [downloadingPdf, setDownloadingPdf] = useState(false);

  const loadReport = useCallback(async () => {
    if (isDemoRoute) {
      const existing = liveState?.demoSession ?? loadDemoSession();
      if (existing && (!demoCaseParam || existing.demoCase.demo_case_id === demoCaseParam)) {
        setDemoSession(existing);
        setLoading(false);
        return;
      }
      if (demoCaseParam) {
        setLoading(true);
        setErrorMsg(null);
        try {
          const [payload, rep] = await Promise.all([
            fetchDemoCase(demoCaseParam),
            fetchDemoReport(demoCaseParam),
          ]);
          const nextSession: DemoSessionState = {
            demoCase: payload,
            result: rep.result,
            generatedAt: rep.created_at,
          };
          saveDemoSession(nextSession);
          setDemoSession(nextSession);
        } catch (err) {
          setErrorMsg(err instanceof Error ? err.message : "Failed to load demo report.");
        } finally {
          setLoading(false);
        }
        return;
      }
      setDemoSession(existing);
      setLoading(false);
      return;
    }
    if (!reportId) return;
    setLoading(true);
    setErrorMsg(null);
    try {
      const detail = await getReportDetail(reportId);
      setReport(detail);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load diagnostic report.");
    } finally {
      setLoading(false);
    }
  }, [demoCaseParam, isDemoRoute, liveState?.demoSession, reportId]);

  useEffect(() => {
    void loadReport();
  }, [loadReport]);

  const handleMarkReviewed = async () => {
    if (!report) return;
    setMarkingReviewed(true);
    try {
      await updateCase(report.case_id, { status: "reviewed" });
      await loadReport();
      showToast("Case marked as reviewed.", "success");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to update case status.");
    } finally {
      setMarkingReviewed(false);
    }
  };

  const handleDownloadPdf = async () => {
    setDownloadingPdf(true);
    setErrorMsg(null);
    try {
      if (isDemoRoute && demoSession) {
        await downloadDemoReportPdf({
          demoCaseId: demoSession.demoCase.demo_case_id,
          demoPatientId: demoSession.demoCase.patient.demo_patient_id,
          demoCaseTitle: demoSession.demoCase.title,
          taskType: demoSession.demoCase.task_type,
          result: demoSession.result,
        });
        showToast("Demo PDF report downloaded (marked Synthetic Demo Data).", "success");
      } else if (reportId) {
        await downloadReportPdf(reportId);
        showToast("Clinical PDF report downloaded.", "success");
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to generate PDF report.");
    } finally {
      setDownloadingPdf(false);
    }
  };

  if (isDemoRoute && !demoSession) {
    return (
      <div className="saas-card" style={{ padding: "2.5rem 2rem", textAlign: "center" }}>
        <span className="hero-pill" style={{ marginBottom: "0.7rem" }}>
          Synthetic Demo Data - Not For Clinical Use
        </span>
        <h1 style={{ margin: "0 0 0.5rem 0", fontSize: "1.45rem", fontWeight: 800 }}>
          No Active Demo Result Yet
        </h1>
        <p className="card-sub" style={{ maxWidth: "520px", margin: "0 auto 1.2rem auto" }}>
          Select a synthetic demo patient case and run the live AI pipeline to inspect Demo Prediction, Confidence, Missing Modalities, Explainability, and PDF download.
        </p>
        <Link to="/analyze?mode=sample" className="btn btn-navy">
          Open Use Sample Data →
        </Link>
      </div>
    );
  }

  if (loading && !liveState?.liveResult && !isDemoRoute) {
    return <PageSkeleton cards={3} />;
  }

  if (errorMsg && !liveState?.liveResult && !isDemoRoute) {
    return <RetryableError message={errorMsg} onRetry={() => void loadReport()} />;
  }

  const live = isDemoRoute ? demoSession?.result : liveState?.liveResult;
  const summary = report?.result_summary ?? null;

  const prediction = live?.predicted_class ?? report?.prediction ?? "—";
  const confidence = live?.calibrated_probability ?? report?.confidence ?? 0;
  const uncertainty = live?.mc_std ?? report?.uncertainty ?? 0;
  const agreementPct = live?.agreement_pct ?? report?.agreement_pct ?? Math.max(0, (1 - uncertainty) * 100);
  const triageTier = live?.triage_tier ?? report?.triage_tier ?? "Tier 2 — StandardReview";
  const triageCode = summary?.triage_code ?? live?.triage_code ?? "tier-2";
  const riskBand = summary?.triage_risk_band ?? live?.triage_risk_band ?? prediction;
  const actionHeadline = summary?.triage_action_headline ?? live?.triage_action_headline ?? triageTier;
  const rationale = summary?.triage_rationale ?? live?.triage_rationale ?? "";
  const nextStep = summary?.recommended_next_step ?? live?.recommended_next_step ?? "";
  const modelVersion = live?.model_version ?? report?.model_version ?? "Unified7ModalityFusionNet";
  const latencyMs = live?.inference_latency_ms ?? report?.latency_ms ?? 0;
  const breakdown = live?.modality_breakdown ?? summary?.modality_breakdown ?? [];
  const availableModalities = report?.modalities_used ?? breakdown.filter((m) => m.present).map((m) => m.modality_key);
  const missingModalities = report?.missing_modalities ?? live?.missing_modalities ?? breakdown.filter((m) => !m.present).map((m) => m.modality_key);
  const tabularAttribs = live?.tabular_attributions ?? summary?.tabular_attributions ?? [];
  const gradcams = live?.gradcam_overlays ?? [];
  const patientLabel = isDemoRoute
    ? `${demoSession?.demoCase.patient.demo_patient_id} — ${demoSession?.demoCase.patient.display_name}`
    : report?.patient_identifier ?? liveState?.patientIdentifier ?? "Patient Record";
  const caseId = report?.case_id ?? live?.case_id ?? "";
  const explainLink = isDemoRoute ? "/explainability/demo" : `/explainability/${encodeURIComponent(reportId ?? "")}`;

  return (
    <div>
      {isDemoRoute && (
        <div
          role="status"
          style={{
            marginBottom: "1rem",
            padding: "0.85rem 1.05rem",
            background: "#fffbeb",
            border: "1px solid #fcd34d",
            borderRadius: "12px",
            color: "#92400e",
            fontSize: "0.86rem",
          }}
        >
          <strong>Synthetic Demo Data - Not For Clinical Use:</strong> This evaluation result ran live on the MammoSense PyTorch pipeline for{" "}
          <strong>{demoSession?.demoCase.patient.demo_patient_id}</strong> ({demoSession?.demoCase.ground_truth_label}) and was <strong>not</strong> written to clinical databases.
        </div>
      )}

      <div className="workspace-header">
        <div>
          <div style={{ display: "flex", gap: "0.5rem", alignItems: "center", flexWrap: "wrap", marginBottom: "0.35rem" }}>
            <span className="hero-pill">
              {isDemoRoute ? "Demo Evaluation Result — Not For Clinical Use" : "Clinical Decision Support Report"}
            </span>
            {report?.case_status && !isDemoRoute && (
              <span className={`status-badge ${report.case_status === "reviewed" || report.case_status === "analyzed" ? "is-done" : "is-created"}`}>
                Case: {report.case_status}
              </span>
            )}
          </div>
          <h1 style={{ margin: 0, fontSize: "1.7rem", fontWeight: 800, letterSpacing: "-0.025em" }}>
            {patientLabel} — {prediction}
          </h1>
          <p className="card-sub" style={{ marginTop: "0.25rem", marginBottom: 0 }}>
            {isDemoRoute ? (
              <>
                Demo Case: <code>{demoSession?.demoCase.demo_case_id}</code> &bull; Model: <strong>{modelVersion}</strong>
                {demoSession?.generatedAt && ` • Evaluated ${new Date(demoSession.generatedAt).toLocaleString()}`}
              </>
            ) : (
              <>
                Report ID: <code>{reportId?.slice(0, 12)}</code> &bull; Model: <strong>{modelVersion}</strong>
                {report?.created_at && ` • Generated ${new Date(report.created_at).toLocaleString()}`}
              </>
            )}
          </p>
        </div>

        <div style={{ display: "flex", gap: "0.55rem", flexWrap: "wrap" }}>
          <Link
            to={explainLink}
            state={isDemoRoute && demoSession ? { demoSession } : live ? { liveResult: live } : undefined}
            className="btn-primary-nav"
          >
            Explainability View →
          </Link>
          <Link
            to={
              isDemoRoute
                ? `/advanced-explainability/demo?demoCase=${encodeURIComponent(demoSession?.demoCase.demo_case_id ?? "demo_high_risk_complete")}`
                : `/advanced-explainability/${encodeURIComponent(reportId ?? "")}`
            }
            className="btn"
          >
            What-If &amp; Counterfactuals →
          </Link>
          <button
            type="button"
            className="btn"
            disabled={downloadingPdf}
            onClick={() => void handleDownloadPdf()}
          >
            {downloadingPdf ? "Generating PDF..." : isDemoRoute ? "Download Demo PDF" : "Download PDF"}
          </button>
          {!isDemoRoute && report && report.case_status !== "reviewed" && (
            <button
              type="button"
              className="btn"
              disabled={markingReviewed}
              onClick={() => void handleMarkReviewed()}
            >
              {markingReviewed ? "Updating..." : "Mark Reviewed"}
            </button>
          )}
          {isDemoRoute ? (
            <>
              <Link to="/analyze?mode=sample" className="btn">
                Load Another Sample
              </Link>
              <button type="button" className="btn" onClick={handleResetDemo}>
                Reset Demo
              </button>
            </>
          ) : (
            <>
              {caseId && (
                <Link to={`/analyze?caseId=${encodeURIComponent(caseId)}`} className="btn">
                  Re-Run / Add Modalities
                </Link>
              )}
              <Link to="/reports" className="btn">
                All Reports
              </Link>
            </>
          )}
        </div>
      </div>

      {errorMsg && <RetryableError message={errorMsg} onRetry={() => void loadReport()} />}

      {/* 1. Clinical Summary Section */}
      <div className="saas-card" style={{ marginBottom: "1.2rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem", marginBottom: "0.7rem" }}>
          <h2 className="card-h" style={{ margin: 0 }}>1. Clinical Summary</h2>
          <span className={`triage-badge ${triageCode}`}>{triageTier}</span>
        </div>
        <div className="decision-hero">
          <div className="hero-top-row">
            <div>
              <div style={{ fontSize: "0.78rem", color: "#64748b", textTransform: "uppercase", fontWeight: 700, letterSpacing: "0.04em" }}>
                {isDemoRoute ? "Demo Prediction & Calibrated Confidence" : "Calibrated Prediction & Risk Level"}
              </div>
              <div className="hero-prob">{(confidence * 100).toFixed(1)}%</div>
              <div style={{ fontSize: "1.02rem", fontWeight: 700, marginTop: "0.2rem" }}>{prediction}</div>
              <div style={{ fontSize: "0.86rem", color: "#334155", marginTop: "0.18rem" }}>{riskBand}</div>
            </div>
            <div>
              <div style={{ fontSize: "0.82rem", color: "#334155", fontWeight: 600, marginTop: "0.15rem", textAlign: "right" }}>
                {actionHeadline}
              </div>
            </div>
          </div>

          <div className="kpi-strip">
            <div className="kpi-cell">
              <div className="kpi-label">{isDemoRoute ? "Demo Confidence & Uncertainty" : "Uncertainty (MC Std)"}</div>
              <div className="kpi-val tabular-nums">{uncertainty.toFixed(4)}</div>
              <div style={{ fontSize: "0.76rem", color: "#64748b" }}>{Math.round(agreementPct)}% agreement across checks</div>
            </div>
            <div className="kpi-cell">
              <div className="kpi-label">Available / Missing Modalities</div>
              <div className="kpi-val tabular-nums">{availableModalities.length} / 7</div>
              <div style={{ fontSize: "0.76rem", color: "#64748b" }}>{availableModalities.map(formatModalityLabel).join(", ")}</div>
            </div>
            <div className="kpi-cell">
              <div className="kpi-label">Inference Time</div>
              <div className="kpi-val tabular-nums">{latencyMs.toFixed(1)} ms</div>
              <div style={{ fontSize: "0.76rem", color: "#64748b" }}>CPU-ready live runtime</div>
            </div>
          </div>

          {rationale && (
            <div style={{ marginTop: "0.85rem", fontSize: "0.86rem", color: "#334155" }}>
              <strong>Clinical Interpretation:</strong> {rationale}
            </div>
          )}
          {nextStep && (
            <div className="next-step-box">
              <strong>Recommended Clinical Next Step:</strong> {nextStep}
            </div>
          )}
        </div>
      </div>

      {/* 2. AI Clinical Assistant & Intelligent Reasoning Layer */}
      <ClinicalAssistantPanel
        reportId={!isDemoRoute ? reportId : undefined}
        demoCaseId={isDemoRoute ? demoSession?.demoCase.demo_case_id : undefined}
      />

      {/* 3. AI Explanation Section — Important & Missing Modalities */}
      <div style={{ marginBottom: "0.45rem" }}>
        <h2 className="card-h" style={{ margin: "0 0 0.55rem 0", fontSize: "1.12rem" }}>
          2. AI Explanation — Modality Gating &amp; Visual/Biomarker Evidence
        </h2>
      </div>
      <MissingModalityPanel
        breakdown={breakdown}
        availableModalities={availableModalities}
        missingModalities={missingModalities}
        availabilityMask={live?.availability_mask ?? summary?.availability_mask}
      />

      {/* 3. Uncertainty & Calibration Dashboard Component */}
      <CalibrationUncertaintyPanel
        confidence={confidence}
        uncertainty={uncertainty}
        agreementPct={agreementPct}
        triageTier={triageTier}
        riskBand={riskBand}
        triageAction={actionHeadline}
        temperatureUsed={live?.temperature_used ?? summary?.temperature_used}
        predictiveEntropy={live?.predictive_entropy ?? summary?.predictive_entropy}
        mutualInformation={live?.mutual_information ?? summary?.mutual_information}
      />

      {/* 4. Visual & Tabular Explainability */}
      <div className="saas-card" style={{ marginBottom: "1.2rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.6rem", marginBottom: "0.65rem" }}>
          <h2 className="card-h" style={{ margin: 0 }}>Explainable Evidence Summary (Grad-CAM &amp; SHAP)</h2>
          <Link
            to={explainLink}
            state={isDemoRoute && demoSession ? { demoSession } : live ? { liveResult: live } : undefined}
            className="btn btn-xs"
          >
            Open Full Explainability View →
          </Link>
        </div>

        {gradcams.length > 0 ? (
          <div style={{ display: "grid", gap: "1rem", marginBottom: "1rem" }}>
            {gradcams.map((ov) => (
              <div key={ov.modality_key} style={{ border: "1px solid #e2e8f0", borderRadius: "10px", padding: "0.9rem" }}>
                <div style={{ fontWeight: 700, fontSize: "0.9rem", marginBottom: "0.55rem" }}>
                  {ov.display_name} (Unimodal Modality Probability: {(ov.predicted_modality_prob * 100).toFixed(1)}%)
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))", gap: "0.75rem" }}>
                  <div>
                    <div style={{ fontSize: "0.75rem", color: "#64748b", marginBottom: "0.25rem" }}>Original Preprocessed</div>
                    <img src={`data:image/png;base64,${ov.original_image_base64}`} alt={`${ov.display_name} original`} style={{ width: "100%", borderRadius: "8px" }} />
                  </div>
                  <div>
                    <div style={{ fontSize: "0.75rem", color: "#64748b", marginBottom: "0.25rem" }}>Grad-CAM</div>
                    <img src={`data:image/png;base64,${ov.gradcam_overlay_base64}`} alt={`${ov.display_name} Grad-CAM`} style={{ width: "100%", borderRadius: "8px" }} />
                  </div>
                  <div>
                    <div style={{ fontSize: "0.75rem", color: "#64748b", marginBottom: "0.25rem" }}>Grad-CAM++</div>
                    <img src={`data:image/png;base64,${ov.gradcam_pp_overlay_base64}`} alt={`${ov.display_name} Grad-CAM++`} style={{ width: "100%", borderRadius: "8px" }} />
                  </div>
                </div>
              </div>
            ))}
          </div>
        ) : (
          summary?.visual_xai_modalities && summary.visual_xai_modalities.length > 0 && (
            <div style={{ padding: "0.75rem 0.9rem", background: "#f8fafc", border: "1px solid #e2e8f0", borderRadius: "10px", fontSize: "0.84rem", marginBottom: "1rem" }}>
              <strong>Privacy Notice:</strong> Imaging XAI ran on{" "}
              {summary.visual_xai_modalities.map((v) => `${v.display_name} (${(v.predicted_modality_prob * 100).toFixed(1)}%)`).join(", ")}.
              Raw patient images and heatmaps are not persisted in SQLite after session close; re-run on the Analyze screen to regenerate overlays.
            </div>
          )
        )}

        {tabularAttribs.length > 0 ? (
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(290px, 1fr))", gap: "1rem" }}>
            {tabularAttribs.map((bundle) => (
              <div key={bundle.modality_key} style={{ border: "1px solid #e2e8f0", borderRadius: "10px", padding: "0.9rem" }}>
                <div style={{ fontWeight: 700, fontSize: "0.9rem", marginBottom: "0.5rem" }}>
                  Top Drivers — {bundle.display_name}
                </div>
                <div className="table-scroll">
                  <table className="saas-table">
                    <thead>
                      <tr>
                        <th>Feature</th>
                        <th>Value</th>
                        <th>SHAP Shift</th>
                      </tr>
                    </thead>
                    <tbody>
                      {bundle.top_features.map((f) => (
                        <tr key={f.feature_name}>
                          <td>{f.feature_name}</td>
                          <td className="tabular-nums">{f.feature_value}</td>
                          <td
                            className="tabular-nums"
                            style={{ color: f.shap_value >= 0 ? "#be123c" : "#1d4ed8", fontWeight: 600 }}
                          >
                            {f.shap_value >= 0 ? "+" : ""}
                            {f.shap_value.toFixed(4)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div style={{ fontSize: "0.84rem", color: "#64748b" }}>No tabular SHAP attributions recorded for this report.</div>
        )}
      </div>

      {/* 5. Collapsible Technical Details (OFF by default) */}
      <div className="saas-card" style={{ marginBottom: "1.2rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <h2 className="card-h" style={{ margin: 0 }}>Technical Telemetry &amp; Raw Calibration Metadata</h2>
          <button
            type="button"
            className="btn btn-xs"
            onClick={() => setShowTechnical((prev) => !prev)}
          >
            {showTechnical ? "Hide Technical Details" : "Show Technical Details"}
          </button>
        </div>

        {showTechnical && (
          <div style={{ marginTop: "0.9rem" }}>
            <pre className="tech-pre">
              {JSON.stringify(
                {
                  mode: isDemoRoute ? "synthetic_demo_evaluation" : "persisted_clinical_report",
                  report_id: isDemoRoute ? `DEMO-${demoSession?.demoCase.demo_case_id}` : (report?.id ?? live?.report_id),
                  case_id: caseId || demoSession?.demoCase.demo_case_id,
                  model_version: modelVersion,
                  raw_logits: live?.raw_logits ?? summary?.raw_logits,
                  raw_probability: live?.raw_probability ?? summary?.raw_probability,
                  calibrated_probability: confidence,
                  temperature_used: live?.temperature_used ?? summary?.temperature_used,
                  mc_mean_probability: live?.mc_mean_probability ?? summary?.mc_mean_probability,
                  mc_std: uncertainty,
                  predictive_entropy: live?.predictive_entropy ?? summary?.predictive_entropy,
                  mutual_information: live?.mutual_information ?? summary?.mutual_information,
                  availability_mask: live?.availability_mask ?? summary?.availability_mask,
                  inference_latency_ms: latencyMs,
                },
                null,
                2
              )}
            </pre>
          </div>
        )}
      </div>

      <ClinicalSafetyBanner compact />
    </div>
  );
}
