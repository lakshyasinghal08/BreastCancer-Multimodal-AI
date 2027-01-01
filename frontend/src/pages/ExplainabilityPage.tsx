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
  getExplainabilitySummary,
} from "../services/api";
import type { DemoSessionState, ExplainabilitySummaryResponse, PredictResponse } from "../types";
import { loadDemoSession, saveDemoSession } from "../utils/demoSession";

export function ExplainabilityPage() {
  const { reportId } = useParams<{ reportId: string }>();
  const { showToast } = useToast();
  const location = useLocation();
  const [searchParams] = useSearchParams();
  const demoCaseParam = searchParams.get("demoCase");
  const isDemoRoute = location.pathname === "/explainability/demo" || reportId === "demo";

  const liveState =
    (location.state as {
      liveResult?: PredictResponse;
      demoSession?: DemoSessionState;
    } | null) ?? null;

  const [demoSession, setDemoSession] = useState<DemoSessionState | null>(
    () => liveState?.demoSession ?? (isDemoRoute ? loadDemoSession() : null)
  );
  const [data, setData] = useState<ExplainabilitySummaryResponse | null>(null);
  const [loading, setLoading] = useState(!isDemoRoute);
  const [downloadingPdf, setDownloadingPdf] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [activeCamTab, setActiveCamTab] = useState<"gradcam" | "gradcampp">("gradcam");
  const [audienceView, setAudienceView] = useState<"clinician" | "researcher">("clinician");

  const loadData = useCallback(async () => {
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
          setErrorMsg(err instanceof Error ? err.message : "Failed to load demo explainability.");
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
      const res = await getExplainabilitySummary(reportId);
      setData(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load explainability analysis.");
    } finally {
      setLoading(false);
    }
  }, [demoCaseParam, isDemoRoute, liveState?.demoSession, reportId]);

  useEffect(() => {
    void loadData();
  }, [loadData]);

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
      setErrorMsg(err instanceof Error ? err.message : "Failed to download PDF report.");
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
          No Active Demo Explainability View
        </h1>
        <p className="card-sub" style={{ maxWidth: "520px", margin: "0 auto 1.2rem auto" }}>
          Select a demo case and run the pipeline under Use Sample Data to view attention weights, Grad-CAM, and SHAP attributions.
        </p>
        <Link to="/analyze?mode=sample" className="btn btn-navy">
          Open Use Sample Data →
        </Link>
      </div>
    );
  }

  if (loading && !data && !isDemoRoute) {
    return <PageSkeleton cards={3} />;
  }

  if (errorMsg && !data && !isDemoRoute) {
    return <RetryableError message={errorMsg} onRetry={() => void loadData()} />;
  }

  // Normalize view fields across Demo Session vs Persisted DB Report
  const activeDemo = isDemoRoute ? demoSession : null;
  if (!activeDemo && !data) return null;

  const predRes = activeDemo?.result ?? liveState?.liveResult;
  const breakdown = activeDemo ? activeDemo.result.modality_breakdown : data!.modality_breakdown;
  const activeSorted = [...breakdown].filter((b) => b.present).sort((a, b) => b.influence_pct - a.influence_pct);
  const dominantMod = activeDemo
    ? activeSorted[0]?.display_name ?? "Balanced"
    : data!.dominant_modality ?? "Balanced Across Inputs";
  const dominantPct = activeDemo
    ? activeSorted[0]?.influence_pct ?? null
    : data!.dominant_influence_pct ?? null;

  const modalitiesUsed = activeDemo
    ? breakdown.filter((m) => m.present).map((m) => m.modality_key)
    : data!.modalities_used;
  const missingModalities = activeDemo
    ? breakdown.filter((m) => !m.present).map((m) => m.modality_key)
    : data!.missing_modalities;
  const prediction = activeDemo ? activeDemo.result.predicted_class : data!.prediction;
  const confidence = activeDemo ? activeDemo.result.calibrated_probability : data!.confidence;
  const uncertainty = activeDemo ? activeDemo.result.mc_std : data!.uncertainty;
  const agreementPct = activeDemo ? activeDemo.result.agreement_pct : data!.agreement_pct;
  const triageTier = activeDemo ? activeDemo.result.triage_tier : data!.triage_tier;
  const latencyMs = activeDemo ? activeDemo.result.inference_latency_ms : data!.latency_ms;
  const modelVersion = activeDemo ? (activeDemo.result.model_version ?? "Unified7ModalityFusionNet") : data!.model_version;
  const gradcams = predRes?.gradcam_overlays ?? [];
  const tabularAttributions = activeDemo ? activeDemo.result.tabular_attributions : data!.tabular_attributions;
  const visualXaiMeta = activeDemo
    ? activeDemo.result.gradcam_overlays.map((g) => ({
        modality_key: g.modality_key,
        display_name: g.display_name,
        predicted_modality_prob: g.predicted_modality_prob,
      }))
    : data!.visual_xai_modalities;

  const humanExplanation = activeDemo
    ? `Across ${modalitiesUsed.length} supplied sample modalities (${modalitiesUsed.join(", ")}), MammoSense assigned ${dominantMod} the highest adaptive attention (${dominantPct?.toFixed(1) ?? "0.0"}%) while mathematically masking ${missingModalities.length} missing modalities to 0.00% weight.`
    : data!.human_explanation;

  const summary = data?.result_summary;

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
          <strong>Synthetic Demo Data - Not For Clinical Use:</strong> Live XAI visualizations below come from synthetic demo persona{" "}
          <strong>{activeDemo?.demoCase.patient.demo_patient_id}</strong> running on real PyTorch weights.
        </div>
      )}

      <div className="workspace-header">
        <div>
          <span className="hero-pill" style={{ marginBottom: "0.4rem" }}>
            {isDemoRoute ? "Demo Explainable AI — Not For Clinical Use" : "Explainable AI & Clinical Reasoning"}
          </span>
          <h1 style={{ margin: 0, fontSize: "1.7rem", fontWeight: 800, letterSpacing: "-0.025em" }}>
            Why did MammoSense make this prediction?
          </h1>
          <p className="card-sub" style={{ marginTop: "0.25rem", marginBottom: 0 }}>
            Patient:{" "}
            <strong>
              {isDemoRoute ? activeDemo?.demoCase.patient.demo_patient_id : data!.patient_identifier}
            </strong>{" "}
            &bull; Task: <strong>{isDemoRoute ? activeDemo?.demoCase.task_type : data!.task_type}</strong>
            {!isDemoRoute && (
              <>
                {" "}
                &bull; Report <code>{data!.report_id.slice(0, 10)}</code>
              </>
            )}
          </p>
        </div>

        <div style={{ display: "flex", gap: "0.55rem", flexWrap: "wrap" }}>
          <button
            type="button"
            className="btn-primary-nav"
            disabled={downloadingPdf}
            onClick={() => void handleDownloadPdf()}
          >
            {downloadingPdf ? "Generating PDF..." : isDemoRoute ? "Download Demo PDF Report" : "Download PDF Report"}
          </button>
          <Link
            to={
              isDemoRoute
                ? `/advanced-explainability/demo?demoCase=${encodeURIComponent(activeDemo?.demoCase.demo_case_id ?? "demo_high_risk_complete")}`
                : `/advanced-explainability/${encodeURIComponent(data!.report_id)}`
            }
            className="btn"
          >
            Counterfactual &amp; What-If Lab →
          </Link>
          <Link
            to={isDemoRoute ? "/results/demo" : `/results/${encodeURIComponent(data!.report_id)}`}
            state={activeDemo ? { demoSession: activeDemo } : undefined}
            className="btn"
          >
            Back to {isDemoRoute ? "Demo Result" : "Result"}
          </Link>
          <Link
            to={isDemoRoute ? "/analyze?mode=sample" : `/analyze?caseId=${encodeURIComponent(data!.case_id)}`}
            className="btn"
          >
            {isDemoRoute ? "Try Another Sample" : "Re-Run Scan Analysis"}
          </Link>
        </div>
      </div>

      {errorMsg && <RetryableError message={errorMsg} onRetry={() => void loadData()} />}

      <div className="saas-card" style={{ marginBottom: "1.2rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem", marginBottom: "0.75rem" }}>
          <h2 className="card-h" style={{ margin: 0 }}>
            {audienceView === "clinician" ? "Clinical AI Reasoning Summary" : "Researcher Attention & Telemetry Summary"}
          </h2>
          <div className="ds-segmented-control" role="tablist" aria-label="Explainability Perspective">
            <button
              type="button"
              role="tab"
              aria-selected={audienceView === "clinician"}
              className={`ds-segment-btn ${audienceView === "clinician" ? "is-active" : ""}`}
              onClick={() => setAudienceView("clinician")}
            >
              For Clinicians
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={audienceView === "researcher"}
              className={`ds-segment-btn ${audienceView === "researcher" ? "is-active" : ""}`}
              onClick={() => setAudienceView("researcher")}
            >
              For Researchers
            </button>
          </div>
        </div>
        <div className="takeaway-callout" style={{ marginBottom: "0.95rem" }}>
          {humanExplanation}
        </div>
        <div className="kpi-strip" style={{ marginTop: 0, paddingTop: 0, borderTop: "none" }}>
          <div className="kpi-cell">
            <div className="kpi-label">Dominant Modality</div>
            <div className="kpi-val" style={{ fontSize: "1.02rem" }}>
              {dominantMod}
            </div>
            <div style={{ fontSize: "0.76rem", color: "#64748b" }}>
              {dominantPct != null
                ? `${dominantPct.toFixed(1)}% of gated decision weight`
                : `${modalitiesUsed.length} active inputs`}
            </div>
          </div>
          <div className="kpi-cell">
            <div className="kpi-label">{isDemoRoute ? "Demo Outcome & Confidence" : "Outcome & Confidence"}</div>
            <div className="kpi-val tabular-nums" style={{ fontSize: "1.02rem" }}>
              {prediction} ({(confidence * 100).toFixed(1)}%)
            </div>
            <div style={{ fontSize: "0.76rem", color: "#64748b" }}>{triageTier}</div>
          </div>
          <div className="kpi-cell">
            <div className="kpi-label">Model &amp; Runtime</div>
            <div className="kpi-val tabular-nums" style={{ fontSize: "1.02rem" }}>
              {latencyMs.toFixed(1)} ms
            </div>
            <div style={{ fontSize: "0.76rem", color: "#64748b" }}>{modelVersion}</div>
          </div>
        </div>

        {audienceView === "researcher" && (
          <div
            style={{
              marginTop: "1rem",
              padding: "0.9rem 1rem",
              borderRadius: "10px",
              background: "#f8fafc",
              border: "1px solid #cbd5e1",
              fontSize: "0.81rem",
            }}
          >
            <div style={{ fontWeight: 700, color: "#0f172a", marginBottom: "0.45rem" }}>
              Mathematical Gating, Temperature Scaling &amp; Epistemic Metrics
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))", gap: "0.55rem" }}>
              <div>7-Bit Mask Mᵢ: <code>[{breakdown.map((b) => (b.present ? 1 : 0)).join(", ")}]</code></div>
              <div>Raw Logit Prob: <strong className="tabular-nums">{predRes?.raw_probability != null ? predRes.raw_probability.toFixed(4) : "—"}</strong></div>
              <div>Temp T: <strong className="tabular-nums">{predRes?.temperature_used ?? summary?.temperature_used ?? "1.0"}</strong></div>
              <div>MC Std (σ): <strong className="tabular-nums">{uncertainty.toFixed(4)}</strong></div>
              <div>Entropy H: <strong className="tabular-nums">{(predRes?.predictive_entropy ?? summary?.predictive_entropy)?.toFixed(4) ?? "—"}</strong></div>
              <div>Mutual Info I: <strong className="tabular-nums">{(predRes?.mutual_information ?? summary?.mutual_information)?.toFixed(4) ?? "—"}</strong></div>
            </div>
          </div>
        )}
      </div>

      <ClinicalAssistantPanel
        reportId={!isDemoRoute ? reportId : undefined}
        demoCaseId={isDemoRoute ? demoSession?.demoCase.demo_case_id : undefined}
      />

      <MissingModalityPanel
        breakdown={breakdown}
        availableModalities={modalitiesUsed}
        missingModalities={missingModalities}
        availabilityMask={predRes?.availability_mask ?? summary?.availability_mask}
      />

      <CalibrationUncertaintyPanel
        confidence={confidence}
        uncertainty={uncertainty}
        agreementPct={agreementPct}
        triageTier={triageTier}
        riskBand={predRes?.triage_risk_band ?? summary?.triage_risk_band ?? prediction}
        triageAction={predRes?.triage_action_headline ?? summary?.triage_action_headline ?? triageTier}
        temperatureUsed={predRes?.temperature_used ?? summary?.temperature_used}
        predictiveEntropy={predRes?.predictive_entropy ?? summary?.predictive_entropy}
        mutualInformation={predRes?.mutual_information ?? summary?.mutual_information}
      />

      {/* Spatial Visual Evidence: Grad-CAM & Grad-CAM++ */}
      <div className="saas-card" style={{ marginBottom: "1.2rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem", marginBottom: "0.75rem" }}>
          <div>
            <h2 className="card-h" style={{ margin: 0 }}>Spatial Imaging Attention (Grad-CAM &amp; Grad-CAM++)</h2>
            <p className="card-sub" style={{ margin: "0.2rem 0 0" }}>
              Highlights anatomical regions driving CNN feature activation for each evaluated diagnostic scan.
            </p>
          </div>
          {gradcams.length > 0 && (
            <div style={{ display: "flex", gap: "0.4rem" }}>
              <button
                type="button"
                className={`btn btn-xs ${activeCamTab === "gradcam" ? "is-active-dark" : ""}`}
                onClick={() => setActiveCamTab("gradcam")}
              >
                Grad-CAM
              </button>
              <button
                type="button"
                className={`btn btn-xs ${activeCamTab === "gradcampp" ? "is-active-dark" : ""}`}
                onClick={() => setActiveCamTab("gradcampp")}
              >
                Grad-CAM++
              </button>
            </div>
          )}
        </div>

        {gradcams.length > 0 ? (
          <div style={{ display: "grid", gap: "1rem" }}>
            {gradcams.map((ov) => (
              <div key={ov.modality_key} style={{ border: "1px solid #e2e8f0", borderRadius: "10px", padding: "0.95rem" }}>
                <div style={{ fontWeight: 700, fontSize: "0.92rem", marginBottom: "0.6rem" }}>
                  {ov.display_name} &mdash; Unimodal Score: {(ov.predicted_modality_prob * 100).toFixed(1)}%
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(180px, 1fr))", gap: "0.85rem" }}>
                  <div>
                    <div style={{ fontSize: "0.76rem", color: "#64748b", marginBottom: "0.25rem" }}>Preprocessed Input</div>
                    <img src={`data:image/png;base64,${ov.original_image_base64}`} alt={`${ov.display_name} preprocessed`} style={{ width: "100%", borderRadius: "8px" }} />
                  </div>
                  <div>
                    <div style={{ fontSize: "0.76rem", color: "#64748b", marginBottom: "0.25rem" }}>
                      {activeCamTab === "gradcam" ? "Grad-CAM Region Overlay" : "Grad-CAM++ Fine Localization"}
                    </div>
                    <img
                      src={`data:image/png;base64,${activeCamTab === "gradcam" ? ov.gradcam_overlay_base64 : ov.gradcam_pp_overlay_base64}`}
                      alt={`${ov.display_name} localization map`}
                      style={{ width: "100%", borderRadius: "8px" }}
                    />
                  </div>
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="empty-state-box">
            {visualXaiMeta.length > 0 ? (
              <>
                Visual scans inspected during this analysis:{" "}
                <strong>
                  {visualXaiMeta
                    .map((v) => `${v.display_name} (${(v.predicted_modality_prob * 100).toFixed(1)}%)`)
                    .join(", ")}
                </strong>
                . Re-run from <Link to={isDemoRoute ? "/analyze?mode=sample" : `/analyze?caseId=${encodeURIComponent(data!.case_id)}`} className="text-link-strong">Analyze</Link> to regenerate overlays.
              </>
            ) : (
              "No imaging modalities were supplied for this case."
            )}
          </div>
        )}
      </div>

      {/* SHAP Feature Importance */}
      <div className="saas-card" style={{ marginBottom: "1.2rem" }}>
        <h2 className="card-h">Tabular &amp; Genomic Feature Importance (Permutation SHAP)</h2>
        <p className="card-sub">
          Positive shifts (crimson) push the predicted probability toward the positive class; negative shifts (cobalt) lower predicted risk.
        </p>

        {tabularAttributions.length === 0 ? (
          <div className="empty-state-box">No tabular clinical, EHR, or RNA_CNV records were supplied for this case.</div>
        ) : (
          <div className="patients-split-grid">
            {tabularAttributions.map((bundle) => {
              const maxAbs = Math.max(...bundle.top_features.map((f) => f.abs_shap_value), 1e-6);
              return (
                <div key={bundle.modality_key} style={{ border: "1px solid #e2e8f0", borderRadius: "10px", padding: "0.95rem" }}>
                  <div style={{ fontWeight: 700, fontSize: "0.92rem", marginBottom: "0.65rem" }}>
                    {bundle.display_name}
                  </div>
                  <div style={{ display: "grid", gap: "0.52rem" }}>
                    {bundle.top_features.map((f) => {
                      const pct = Math.min(100, (f.abs_shap_value / maxAbs) * 100);
                      const isPos = f.shap_value >= 0;
                      return (
                        <div key={f.feature_name} style={{ fontSize: "0.8rem" }}>
                          <div style={{ display: "flex", justifyContent: "space-between", marginBottom: "0.18rem" }}>
                            <span>
                              <strong>{f.feature_name}</strong>{" "}
                              <span style={{ color: "#64748b" }}>(val: {f.feature_value})</span>
                            </span>
                            <span className="tabular-nums" style={{ fontWeight: 700, color: isPos ? "#be123c" : "#1d4ed8" }}>
                              {isPos ? "+" : ""}
                              {f.shap_value.toFixed(4)}
                            </span>
                          </div>
                          <div className="attention-track" style={{ height: "7px" }}>
                            <div
                              className="attention-fill"
                              style={{
                                width: `${pct}%`,
                                background: isPos ? "#be123c" : "#1d4ed8",
                              }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      <ClinicalSafetyBanner />
    </div>
  );
}
