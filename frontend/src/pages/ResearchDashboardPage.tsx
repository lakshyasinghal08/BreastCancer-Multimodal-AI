import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ClinicalSafetyBanner } from "../components/ClinicalSafetyBanner";
import { PageSkeleton, RetryableError } from "../components/ErrorBoundary";
import {
  AblationChart,
  CalibrationChart,
  ComparisonTable,
  ConfusionMatrix,
  DatasetExplorer,
  EvidenceCardSection,
  ResearchMetricTile,
  ROCChart,
} from "../components/research";
import { SaasCard, StatusBadge } from "../components/ui";
import {
  fetchResearchAblation,
  fetchResearchComparison,
  fetchResearchDataset,
  fetchResearchMetrics,
  fetchResearchMissingModality,
} from "../services/api";
import type {
  DatasetExplorerResponse,
  MissingModalityResponse,
  ResearchAblationResponse,
  ResearchComparisonResponse,
  ResearchMetricsResponse,
} from "../types";

type DashboardTab =
  | "all"
  | "performance"
  | "comparison"
  | "ablations"
  | "calibration"
  | "evidence"
  | "dataset";

export function ResearchDashboardPage() {
  const [activeTab, setActiveTab] = useState<DashboardTab>("all");
  const [metrics, setMetrics] = useState<ResearchMetricsResponse | null>(null);
  const [comparison, setComparison] = useState<ResearchComparisonResponse | null>(null);
  const [ablation, setAblation] = useState<ResearchAblationResponse | null>(null);
  const [missingMod, setMissingMod] = useState<MissingModalityResponse | null>(null);
  const [dataset, setDataset] = useState<DatasetExplorerResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [m, c, a, mm, d] = await Promise.all([
        fetchResearchMetrics(0.5),
        fetchResearchComparison(),
        fetchResearchAblation(),
        fetchResearchMissingModality(),
        fetchResearchDataset(),
      ]);
      setMetrics(m);
      setComparison(c);
      setAblation(a);
      setMissingMod(mm);
      setDataset(d);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load verified research analytics.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  const showSection = (tab: Exclude<DashboardTab, "all">) =>
    activeTab === "all" || activeTab === tab;

  return (
    <div className="saas-section" style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
      <header
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "flex-end",
          flexWrap: "wrap",
          gap: "1rem",
        }}
      >
        <div>
          <span className="tech-pill" style={{ marginBottom: "0.45rem" }}>
            Phase 8 — Experimental Validation &amp; Publication Analytics
          </span>
          <h1 style={{ margin: 0, fontSize: "1.8rem", fontWeight: 800, letterSpacing: "-0.025em", color: "#0f172a" }}>
            Research Validation Dashboard
          </h1>
          <p className="card-sub" style={{ marginTop: "0.35rem", marginBottom: 0 }}>
            Live scientific analytics served strictly from frozen Phase 1–6 checkpoints, 5-fold patient-disjoint OOF predictions, and verified CSV evaluation logs — zero fabricated metrics.
          </p>
        </div>
        <div style={{ display: "flex", gap: "0.55rem", flexWrap: "wrap" }}>
          <Link to="/dataset-explorer" className="btn btn-xs">
            Dataset Explorer &rarr;
          </Link>
          <Link to="/research" className="btn btn-xs">
            Raw Benchmark Tables
          </Link>
          <Link to="/analyze?mode=sample" className="btn btn-navy btn-xs">
            Try Live AI Inference
          </Link>
        </div>
      </header>

      <ClinicalSafetyBanner />

      {loading && <PageSkeleton cards={4} />}
      {error && !loading && <RetryableError message={error} onRetry={() => void loadAll()} />}

      {!loading && !error && metrics && comparison && ablation && missingMod && dataset && (
        <>
          <div
            className="saas-card"
            style={{
              padding: "0.75rem 1rem",
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              flexWrap: "wrap",
              gap: "0.75rem",
            }}
          >
            <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }} role="tablist" aria-label="Research sections">
              {(
                [
                  { id: "all", label: "All Sections" },
                  { id: "performance", label: "Performance & Curves" },
                  { id: "comparison", label: "Models & Efficiency" },
                  { id: "ablations", label: "Ablations & Missingness" },
                  { id: "calibration", label: "Calibration & Triage" },
                  { id: "evidence", label: "Publication Evidence" },
                  { id: "dataset", label: "Dataset Explorer" },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  role="tab"
                  aria-selected={activeTab === tab.id}
                  className={`btn btn-xs ${activeTab === tab.id ? "btn-navy" : ""}`}
                  onClick={() => setActiveTab(tab.id)}
                >
                  {tab.label}
                </button>
              ))}
            </div>
            <div style={{ display: "flex", gap: "0.45rem", alignItems: "center", flexWrap: "wrap" }}>
              <StatusBadge tone="success">Zero Leakage Verified</StatusBadge>
              <StatusBadge tone="info">n={metrics.overview.cohort_size} TCGA OOF</StatusBadge>
            </div>
          </div>

          {showSection("performance") && (
            <>
              <SaasCard>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", flexWrap: "wrap", gap: "0.5rem", marginBottom: "0.85rem" }}>
                  <div>
                    <h2 style={{ margin: 0, fontSize: "1.12rem", color: "#0f172a" }}>
                      1. Model Performance Overview
                    </h2>
                    <p style={{ margin: "0.2rem 0 0", fontSize: "0.82rem", color: "#64748b" }}>
                      {metrics.overview.proposed_model_name} &bull; {metrics.overview.evaluation_protocol}
                    </p>
                  </div>
                  <StatusBadge tone="info">
                    Detached Core: {metrics.overview.detached_core_params_m.toFixed(4)}M Params (
                    {metrics.overview.cpu_mean_ms.toFixed(2)} ms CPU)
                  </StatusBadge>
                </div>

                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: "0.8rem" }}>
                  <ResearchMetricTile
                    title="OOF ROC-AUC"
                    value={metrics.overview.roc_auc.toFixed(4)}
                    deltaLabel={`+${metrics.overview.auc_delta_vs_concat.toFixed(4)} vs Concat`}
                    deltaTone="success"
                    subtitle={`95% Bootstrap CI ${metrics.overview.roc_auc_95ci}`}
                    plainMeaning="Threshold-independent discrimination between pathologic T2+ and T1 tumors across partial modalities."
                  />
                  <ResearchMetricTile
                    title="OOF F1-Score"
                    value={metrics.overview.f1_score.toFixed(4)}
                    deltaLabel={`+${metrics.overview.f1_delta_vs_concat.toFixed(4)} vs Concat`}
                    deltaTone="success"
                    subtitle={`PR-AUC ${metrics.overview.pr_auc.toFixed(4)}`}
                    plainMeaning="Harmonic balance of sensitivity and positive predictive precision under incomplete patient records."
                  />
                  <ResearchMetricTile
                    title="OOF Accuracy"
                    value={`${(metrics.overview.accuracy * 100).toFixed(2)}%`}
                    subtitle={`Balanced Acc ${(metrics.overview.balanced_accuracy * 100).toFixed(1)}%`}
                    plainMeaning="Fraction of patients assigned the correct pathologic staging label out-of-fold."
                  />
                  <ResearchMetricTile
                    title="Sensitivity / Precision"
                    value={`${(metrics.overview.recall_sensitivity * 100).toFixed(1)}%`}
                    subtitle={`Precision ${(metrics.overview.precision * 100).toFixed(1)}% · Spec ${(metrics.overview.specificity * 100).toFixed(1)}%`}
                    plainMeaning="Operating sensitivity and precision measured on saved calibrated OOF probabilities at p ≥ 0.50."
                  />
                  <ResearchMetricTile
                    title="Calibrated ECE"
                    value={metrics.overview.ece_calibrated.toFixed(4)}
                    deltaLabel={`-${metrics.overview.ece_reduction_pct.toFixed(1)}% vs Raw`}
                    deltaTone="success"
                    subtitle={`Brier ${metrics.overview.brier_score_calibrated.toFixed(4)} (Raw ${metrics.overview.brier_score_raw.toFixed(4)})`}
                    plainMeaning="How closely predicted risk probabilities match real observed outcome frequencies."
                  />
                  <ResearchMetricTile
                    title="Compute Footprint"
                    value={`${metrics.overview.cpu_mean_ms.toFixed(2)} ms`}
                    deltaLabel="CPU Verified"
                    deltaTone="info"
                    subtitle={`Weight ${metrics.overview.detached_core_weight_mb.toFixed(3)} MB · GPU: ${metrics.overview.gpu_latency_status}`}
                    plainMeaning="Single-patient fusion execution speed on CPU without heavyweight GPU infrastructure."
                  />
                </div>
              </SaasCard>

              <SaasCard>
                <div style={{ marginBottom: "0.75rem" }}>
                  <h2 style={{ margin: 0, fontSize: "1.12rem", color: "#0f172a" }}>
                    2. ROC Curve &amp; Precision-Recall Analysis
                  </h2>
                  <p style={{ margin: "0.2rem 0 0", fontSize: "0.82rem", color: "#64748b" }}>
                    Compare all TCGA multimodal fusion baselines simultaneously or inspect individual unimodal experts.
                  </p>
                </div>
                <ROCChart curveModels={metrics.curve_models} />
              </SaasCard>

              <SaasCard>
                <div style={{ marginBottom: "0.75rem" }}>
                  <h2 style={{ margin: 0, fontSize: "1.12rem", color: "#0f172a" }}>
                    3. Interactive Confusion Matrix &amp; Threshold Explorer
                  </h2>
                  <p style={{ margin: "0.2rem 0 0", fontSize: "0.82rem", color: "#64748b" }}>
                    Inspect True Positives, False Positives, True Negatives, and False Negatives across operating thresholds.
                  </p>
                </div>
                <ConfusionMatrix curveModels={metrics.curve_models} />
              </SaasCard>
            </>
          )}

          {showSection("comparison") && (
            <SaasCard>
              <div style={{ marginBottom: "0.75rem" }}>
                <h2 style={{ margin: 0, fontSize: "1.12rem", color: "#0f172a" }}>
                  4. Model Comparison &amp; Detached Computational Efficiency
                </h2>
                <p style={{ margin: "0.2rem 0 0", fontSize: "0.82rem", color: "#64748b" }}>
                  Track A/B screening benchmarks kept cleanly separated from paired TCGA multimodal CV evaluation.
                </p>
              </div>
              <ComparisonTable
                multimodalModels={comparison.multimodal_models}
                unimodalModels={comparison.unimodal_models}
                efficiencyBenchmarks={comparison.efficiency_benchmarks}
                highlights={comparison.highlights}
              />
            </SaasCard>
          )}

          {showSection("ablations") && (
            <SaasCard>
              <div style={{ marginBottom: "0.75rem" }}>
                <h2 style={{ margin: 0, fontSize: "1.12rem", color: "#0f172a" }}>
                  5. Ablation Studies, Missing-Modality Resilience &amp; Noise Stress Tests
                </h2>
                <p style={{ margin: "0.2rem 0 0", fontSize: "0.82rem", color: "#64748b" }}>
                  Direct empirical proof for RNA PCA-16 compression, gated attention masking, missing-modality drops (Exp 5–6), and BUSI noise degradation (Exp 7).
                </p>
              </div>
              <AblationChart ablation={ablation} missingModality={missingMod} />
            </SaasCard>
          )}

          {showSection("calibration") && (
            <SaasCard>
              <div style={{ marginBottom: "0.75rem" }}>
                <h2 style={{ margin: 0, fontSize: "1.12rem", color: "#0f172a" }}>
                  6. Calibration Reliability, Uncertainty Quantification &amp; Clinical Triage
                </h2>
                <p style={{ margin: "0.2rem 0 0", fontSize: "0.82rem", color: "#64748b" }}>
                  Val-fit temperature scaling and 20-pass MC Dropout uncertainty routing into 3 safety tiers.
                </p>
              </div>
              <CalibrationChart
                summary={metrics.calibration_summary}
                rawBins={metrics.calibration_raw_bins}
                calibratedBins={metrics.calibration_calibrated_bins}
                confidenceHistogram={metrics.confidence_histogram}
                triageTiers={metrics.triage_tiers}
                uncertaintyHistogram={metrics.uncertainty_histogram}
              />
            </SaasCard>
          )}

          {showSection("evidence") && (
            <SaasCard>
              <div style={{ marginBottom: "0.75rem" }}>
                <h2 style={{ margin: 0, fontSize: "1.12rem", color: "#0f172a" }}>
                  7. Experiment Timeline, Statistical Tests &amp; Publication Evidence
                </h2>
                <p style={{ margin: "0.2rem 0 0", fontSize: "0.82rem", color: "#64748b" }}>
                  Research gaps mapped directly to architectural mechanisms, statistical DeLong/McNemar audits, and transparent limitations.
                </p>
              </div>
              <EvidenceCardSection
                timeline={metrics.experiment_timeline}
                evidence={metrics.publication_evidence}
                attentionWeights={metrics.attention_weights}
                statisticalValidation={metrics.statistical_validation}
              />
            </SaasCard>
          )}

          {showSection("dataset") && (
            <SaasCard>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", flexWrap: "wrap", gap: "0.5rem", marginBottom: "0.75rem" }}>
                <div>
                  <h2 style={{ margin: 0, fontSize: "1.12rem", color: "#0f172a" }}>
                    8. Anonymized Multimodal Dataset Explorer
                  </h2>
                  <p style={{ margin: "0.2rem 0 0", fontSize: "0.82rem", color: "#64748b" }}>
                    Aggregate cohort counts, class balances, 7-modality availability, and zero-leakage patient split audits.
                  </p>
                </div>
                <Link to="/advanced-explainability/demo" className="btn btn-xs">
              Counterfactual &amp; What-If Lab &rarr;
            </Link>
            <Link to="/dataset-explorer" className="btn btn-xs">
                  Open Dedicated Explorer &rarr;
                </Link>
              </div>
              <DatasetExplorer data={dataset} />
            </SaasCard>
          )}
        </>
      )}
    </div>
  );
}
