import { useCallback, useEffect, useState } from "react";
import { Link, useLocation, useParams } from "react-router-dom";
import { CalibrationUncertaintyPanel } from "../components/CalibrationUncertaintyPanel";
import { ClinicalSafetyBanner } from "../components/ClinicalSafetyBanner";
import { PageSkeleton, RetryableError } from "../components/ErrorBoundary";
import { MissingModalityPanel } from "../components/MissingModalityPanel";
import { useToast } from "../hooks/useToast";
import { downloadReportPdf, getExplainabilitySummary } from "../services/api";
import type { ExplainabilitySummaryResponse, PredictResponse } from "../types";

export function ExplainabilityPage() {
  const { reportId } = useParams<{ reportId: string }>();
  const { showToast } = useToast();
  const location = useLocation();
  const liveState = (location.state as { liveResult?: PredictResponse } | null) ?? null;

  const [data, setData] = useState<ExplainabilitySummaryResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [downloadingPdf, setDownloadingPdf] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [activeCamTab, setActiveCamTab] = useState<"gradcam" | "gradcampp">("gradcam");

  const loadData = useCallback(async () => {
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
  }, [reportId]);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const handleDownloadPdf = async () => {
    if (!reportId) return;
    setDownloadingPdf(true);
    setErrorMsg(null);
    try {
      await downloadReportPdf(reportId);
      showToast("Clinical PDF report downloaded.", "success");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to download PDF report.");
    } finally {
      setDownloadingPdf(false);
    }
  };

  if (loading && !data) {
    return <PageSkeleton cards={3} />;
  }

  if (errorMsg && !data) {
    return <RetryableError message={errorMsg} onRetry={() => void loadData()} />;
  }

  if (!data) return null;

  const summary = data.result_summary;
  const gradcams = liveState?.liveResult?.gradcam_overlays ?? [];

  return (
    <div>
      <div className="workspace-header">
        <div>
          <span className="hero-pill" style={{ marginBottom: "0.4rem" }}>
            Explainable AI &amp; Clinical Reasoning
          </span>
          <h1 style={{ margin: 0, fontSize: "1.7rem", fontWeight: 800, letterSpacing: "-0.025em" }}>
            Why did MammoSense make this prediction?
          </h1>
          <p className="card-sub" style={{ marginTop: "0.25rem", marginBottom: 0 }}>
            Patient: <strong>{data.patient_identifier}</strong> &bull; Task: <strong>{data.task_type}</strong> &bull; Report <code>{data.report_id.slice(0, 10)}</code>
          </p>
        </div>

        <div style={{ display: "flex", gap: "0.55rem", flexWrap: "wrap" }}>
          <button
            type="button"
            className="btn-primary-nav"
            disabled={downloadingPdf}
            onClick={() => void handleDownloadPdf()}
          >
            {downloadingPdf ? "Generating PDF..." : "Download PDF Report"}
          </button>
          <Link to={`/results/${encodeURIComponent(data.report_id)}`} className="btn">
            Back to Result
          </Link>
          <Link to={`/analyze?caseId=${encodeURIComponent(data.case_id)}`} className="btn">
            Re-Run Scan Analysis
          </Link>
        </div>
      </div>

      {errorMsg && <RetryableError message={errorMsg} onRetry={() => void loadData()} />}

      {/* Plain-English Decision Rationale */}
      <div className="saas-card" style={{ marginBottom: "1.2rem" }}>
        <h2 className="card-h">Human-Readable AI Reasoning</h2>
        <div className="takeaway-callout" style={{ marginBottom: "0.95rem" }}>
          {data.human_explanation}
        </div>
        <div className="kpi-strip" style={{ marginTop: 0, paddingTop: 0, borderTop: "none" }}>
          <div className="kpi-cell">
            <div className="kpi-label">Dominant Modality</div>
            <div className="kpi-val" style={{ fontSize: "1.02rem" }}>
              {data.dominant_modality ?? "Balanced Across Inputs"}
            </div>
            <div style={{ fontSize: "0.76rem", color: "#64748b" }}>
              {data.dominant_influence_pct != null
                ? `${data.dominant_influence_pct.toFixed(1)}% of gated decision weight`
                : `${data.modalities_used.length} active inputs`}
            </div>
          </div>
          <div className="kpi-cell">
            <div className="kpi-label">Outcome &amp; Confidence</div>
            <div className="kpi-val tabular-nums" style={{ fontSize: "1.02rem" }}>
              {data.prediction} ({(data.confidence * 100).toFixed(1)}%)
            </div>
            <div style={{ fontSize: "0.76rem", color: "#64748b" }}>
              {data.triage_tier}
            </div>
          </div>
          <div className="kpi-cell">
            <div className="kpi-label">Model &amp; Runtime</div>
            <div className="kpi-val tabular-nums" style={{ fontSize: "1.02rem" }}>
              {data.latency_ms.toFixed(1)} ms
            </div>
            <div style={{ fontSize: "0.76rem", color: "#64748b" }}>{data.model_version}</div>
          </div>
        </div>
      </div>

      {/* Missing Modality Intelligence Panel */}
      <MissingModalityPanel
        breakdown={data.modality_breakdown}
        availableModalities={data.modalities_used}
        missingModalities={data.missing_modalities}
        availabilityMask={summary?.availability_mask}
      />

      {/* Uncertainty & Calibration Panel */}
      <CalibrationUncertaintyPanel
        confidence={data.confidence}
        uncertainty={data.uncertainty}
        agreementPct={data.agreement_pct}
        triageTier={data.triage_tier}
        riskBand={summary?.triage_risk_band ?? data.prediction}
        triageAction={summary?.triage_action_headline ?? data.triage_tier}
        temperatureUsed={summary?.temperature_used}
        predictiveEntropy={summary?.predictive_entropy}
        mutualInformation={summary?.mutual_information}
      />

      {/* Spatial Visual Evidence: Grad-CAM & Grad-CAM++ */}
      <div className="saas-card" style={{ marginBottom: "1.2rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem", marginBottom: "0.75rem" }}>
          <div>
            <h2 className="card-h" style={{ margin: 0 }}>Spatial Imaging Attention (Grad-CAM &amp; Grad-CAM++)</h2>
            <p className="card-sub" style={{ margin: "0.2rem 0 0" }}>
              Highlights anatomical regions driving CNN feature activation for each uploaded diagnostic scan.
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
            {data.visual_xai_modalities.length > 0 ? (
              <>
                Visual scans inspected during this analysis:{" "}
                <strong>
                  {data.visual_xai_modalities
                    .map((v) => `${v.display_name} (${(v.predicted_modality_prob * 100).toFixed(1)}%)`)
                    .join(", ")}
                </strong>
                . Raw scans and pixel overlays are not permanently persisted in SQLite for patient privacy;{" "}
                <Link to={`/analyze?caseId=${encodeURIComponent(data.case_id)}`} className="text-link-strong">
                  re-upload the scan to view live Grad-CAM overlays
                </Link>.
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

        {data.tabular_attributions.length === 0 ? (
          <div className="empty-state-box">No tabular clinical, EHR, or RNA_CNV records were supplied for this case.</div>
        ) : (
          <div className="patients-split-grid">
            {data.tabular_attributions.map((bundle) => {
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

      {/* Clinical Safety Layer */}
      <ClinicalSafetyBanner />
    </div>
  );
}
