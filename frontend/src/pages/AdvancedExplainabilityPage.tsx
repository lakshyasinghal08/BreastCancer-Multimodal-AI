import { useCallback, useEffect, useState } from "react";
import { Link, useLocation, useParams, useSearchParams } from "react-router-dom";
import { ClinicalSafetyBanner } from "../components/ClinicalSafetyBanner";
import { PageSkeleton, RetryableError } from "../components/ErrorBoundary";
import {
  ConfidenceSimulator,
  CounterfactualCard,
  FeatureImportanceChart,
  ModalityExplorer,
  ReasoningTimeline,
  WhatIfSimulator,
} from "../components/explainability";
import { SaasCard, StatusBadge } from "../components/ui";
import { useToast } from "../hooks/useToast";
import {
  fetchCounterfactualExplanation,
  fetchDemoCases,
  fetchModalityImpact,
  runWhatIfSimulation,
} from "../services/api";
import type {
  CounterfactualResponse,
  DemoCaseListItem,
  ModalityBreakdownItem,
  ModalityImpactResponse,
  SimulationResponse,
} from "../types";
import { loadDemoSession } from "../utils/demoSession";

export function AdvancedExplainabilityPage() {
  const { reportId } = useParams<{ reportId?: string }>();
  const [searchParams, setSearchParams] = useSearchParams();
  const location = useLocation();
  const { showToast } = useToast();

  const storedDemo = loadDemoSession();
  const isExplicitDemoPath = location.pathname === "/advanced-explainability/demo" || reportId === "demo";
  const initialResolvedId =
    searchParams.get("demoCase") ||
    (!isExplicitDemoPath && reportId ? reportId : storedDemo?.demoCase.demo_case_id || "demo_high_risk_complete");

  const [targetId, setTargetId] = useState<string>(initialResolvedId);
  const [mode, setMode] = useState<"clinician" | "researcher">("clinician");
  const [demoChoices, setDemoChoices] = useState<DemoCaseListItem[]>([]);
  const [cfData, setCfData] = useState<CounterfactualResponse | null>(null);
  const [impactData, setImpactData] = useState<ModalityImpactResponse | null>(null);
  const [simResult, setSimResult] = useState<SimulationResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [simulating, setSimulating] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [simError, setSimError] = useState<string | null>(null);

  useEffect(() => {
    void fetchDemoCases()
      .then((res) => setDemoChoices(res.cases))
      .catch(() => setDemoChoices([]));
  }, []);

  const loadAll = useCallback(async (resolvedId: string) => {
    setLoading(true);
    setErrorMsg(null);
    setSimResult(null);
    setSimError(null);
    try {
      const [cf, mi] = await Promise.all([
        fetchCounterfactualExplanation(resolvedId),
        fetchModalityImpact(resolvedId),
      ]);
      setCfData(cf);
      setImpactData(mi);
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : "Failed to load counterfactual & simulation analysis."
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadAll(targetId);
  }, [loadAll, targetId]);

  const handleRunSimulation = async (
    removedModalities: string[],
    modifiedFeatures: Record<string, number>
  ) => {
    setSimulating(true);
    setSimError(null);
    try {
      const res = await runWhatIfSimulation(targetId, {
        removed_modalities: removedModalities,
        modified_features: modifiedFeatures,
      });
      setSimResult(res);
      showToast("What-If simulation updated from live PyTorch fusion model.", "success");
    } catch (err) {
      setSimError(err instanceof Error ? err.message : "Failed to run what-if simulation.");
    } finally {
      setSimulating(false);
    }
  };

  const handleQuickDrop = (modalityKey: string) => {
    void handleRunSimulation([modalityKey], {});
  };

  const breakdownFromState: ModalityBreakdownItem[] = impactData
    ? impactData.impacts.map((imp, idx) => ({
        slot_index: idx,
        modality_key: imp.modality,
        display_name: imp.display_name,
        mask_value: imp.present ? 1 : 0,
        present: imp.present,
        attention_weight: imp.attention_weight,
        influence_pct: imp.importance,
        plain_status: imp.plain_explanation,
        source_type: imp.source_type,
      }))
    : [];

  return (
    <div className="saas-section" style={{ display: "flex", flexDirection: "column", gap: "1.2rem" }}>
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
            Phase 9 — Interactive Counterfactuals &amp; What-If Clinical Intelligence
          </span>
          <h1 style={{ margin: 0, fontSize: "1.8rem", fontWeight: 800, letterSpacing: "-0.025em", color: "#0f172a" }}>
            Counterfactual &amp; What-If Explainability Lab
          </h1>
          <p className="card-sub" style={{ marginTop: "0.3rem", marginBottom: 0 }}>
            Inspect decision-boundary sensitivity, simulate missing modalities live on PyTorch, and compare Clinician vs Researcher perspectives.
          </p>
        </div>

        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", alignItems: "center" }}>
          <div style={{ display: "inline-flex", border: "1px solid #cbd5e1", borderRadius: 8, overflow: "hidden" }} role="group" aria-label="Audience perspective toggle">
            <button
              type="button"
              className={`btn btn-xs ${mode === "clinician" ? "btn-navy" : ""}`}
              style={{ borderRadius: 0, border: "none" }}
              onClick={() => setMode("clinician")}
            >
              Clinician Mode
            </button>
            <button
              type="button"
              className={`btn btn-xs ${mode === "researcher" ? "btn-navy" : ""}`}
              style={{ borderRadius: 0, border: "none" }}
              onClick={() => setMode("researcher")}
            >
              Researcher Mode
            </button>
          </div>
          <Link to="/research-dashboard" className="btn btn-xs">
            Research Validation &rarr;
          </Link>
        </div>
      </header>

      <ClinicalSafetyBanner />

      <div
        role="note"
        style={{
          padding: "0.75rem 1rem",
          borderRadius: 10,
          background: "#fffbeb",
          border: "1px solid #fcd34d",
          color: "#92400e",
          fontSize: "0.84rem",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "0.75rem",
        }}
      >
        <span>
          <strong>Model-Behaviour Notice:</strong> These explanations describe AI model behaviour and are not medical recommendations.
        </span>
        {demoChoices.length > 0 && (isExplicitDemoPath || !reportId || reportId.startsWith("demo")) && (
          <label style={{ display: "inline-flex", alignItems: "center", gap: "0.45rem", fontWeight: 600 }}>
            <span>Inspect Sample Case:</span>
            <select
              className="input-field"
              style={{ width: "auto", padding: "0.28rem 0.55rem", fontSize: "0.8rem" }}
              value={targetId}
              onChange={(e) => {
                const nextId = e.target.value;
                setTargetId(nextId);
                setSearchParams({ demoCase: nextId });
              }}
              aria-label="Select sample case for counterfactual and what-if simulation"
            >
              {demoChoices.map((c) => (
                <option key={c.demo_case_id} value={c.demo_case_id}>
                  {c.title}
                </option>
              ))}
            </select>
          </label>
        )}
      </div>

      {loading && <PageSkeleton cards={4} />}
      {errorMsg && !loading && <RetryableError message={errorMsg} onRetry={() => void loadAll(targetId)} />}

      {!loading && !errorMsg && cfData && impactData && (
        <>
          {mode === "clinician" ? (
            <SaasCard>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem", marginBottom: "0.65rem" }}>
                <h2 style={{ margin: 0, fontSize: "1.05rem", color: "#0f172a" }}>
                  Clinician Summary — Simplified Case Understanding
                </h2>
                <StatusBadge tone="success">Clinician Mode Active</StatusBadge>
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))", gap: "0.75rem" }}>
                <div style={{ border: "1px solid #e2e8f0", borderRadius: 9, padding: "0.75rem", background: "#f8fafc" }}>
                  <div style={{ fontSize: "0.72rem", fontWeight: 700, color: "#64748b", textTransform: "uppercase" }}>
                    Main Reason Influencing AI
                  </div>
                  <div style={{ fontSize: "0.9rem", fontWeight: 700, color: "#0f172a", marginTop: "0.2rem" }}>
                    {impactData.impacts.find((i) => i.modality === impactData.modality)?.display_name ?? impactData.modality} ({impactData.importance.toFixed(1)}%)
                  </div>
                </div>
                <div style={{ border: "1px solid #e2e8f0", borderRadius: 9, padding: "0.75rem", background: "#f8fafc" }}>
                  <div style={{ fontSize: "0.72rem", fontWeight: 700, color: "#64748b", textTransform: "uppercase" }}>
                    Confidence Level
                  </div>
                  <div style={{ fontSize: "0.9rem", fontWeight: 700, color: "#0f4c81", marginTop: "0.2rem" }}>
                    {cfData.current_prediction.confidence_pct.toFixed(1)}% ({cfData.current_prediction.prediction})
                  </div>
                </div>
                <div style={{ border: "1px solid #e2e8f0", borderRadius: 9, padding: "0.75rem", background: "#f8fafc" }}>
                  <div style={{ fontSize: "0.72rem", fontWeight: 700, color: "#64748b", textTransform: "uppercase" }}>
                    Information Quality
                  </div>
                  <div style={{ fontSize: "0.9rem", fontWeight: 700, color: "#0f172a", marginTop: "0.2rem" }}>
                    {cfData.current_prediction.active_modalities.length} of 7 Modalities Present
                  </div>
                </div>
                <div style={{ border: "1px solid #e2e8f0", borderRadius: 9, padding: "0.75rem", background: "#f8fafc" }}>
                  <div style={{ fontSize: "0.72rem", fontWeight: 700, color: "#64748b", textTransform: "uppercase" }}>
                    Recommended Review
                  </div>
                  <div style={{ fontSize: "0.9rem", fontWeight: 700, color: "#059669", marginTop: "0.2rem" }}>
                    {cfData.current_prediction.triage_tier}
                  </div>
                </div>
              </div>
            </SaasCard>
          ) : (
            <SaasCard>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem", marginBottom: "0.65rem" }}>
                <h2 style={{ margin: 0, fontSize: "1.05rem", color: "#0f172a" }}>
                  Researcher Telemetry — Raw Attention, Uncertainty &amp; Boundary Margin
                </h2>
                <StatusBadge tone="info">Researcher Mode Active</StatusBadge>
              </div>
              <div className="tabular-nums" style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))", gap: "0.7rem", fontSize: "0.82rem" }}>
                <div style={{ padding: "0.65rem", borderRadius: 8, background: "#f8fafc", border: "1px solid #e2e8f0" }}>
                  <div style={{ color: "#64748b", fontSize: "0.72rem" }}>Calibrated / Raw Prob</div>
                  <strong>{cfData.current_prediction.confidence.toFixed(4)} / {cfData.current_prediction.raw_probability.toFixed(4)}</strong>
                </div>
                <div style={{ padding: "0.65rem", borderRadius: 8, background: "#f8fafc", border: "1px solid #e2e8f0" }}>
                  <div style={{ color: "#64748b", fontSize: "0.72rem" }}>MC Dropout Uncertainty (&sigma;)</div>
                  <strong>{cfData.current_prediction.mc_std.toFixed(6)} ({cfData.current_prediction.agreement_pct.toFixed(1)}%)</strong>
                </div>
                <div style={{ padding: "0.65rem", borderRadius: 8, background: "#f8fafc", border: "1px solid #e2e8f0" }}>
                  <div style={{ color: "#64748b", fontSize: "0.72rem" }}>Boundary Margin |p - 0.5|</div>
                  <strong>{cfData.decision_boundary_distance.toFixed(4)}</strong>
                </div>
                <div style={{ padding: "0.65rem", borderRadius: 8, background: "#f8fafc", border: "1px solid #e2e8f0" }}>
                  <div style={{ color: "#64748b", fontSize: "0.72rem" }}>Top Attention Weight</div>
                  <strong>{impactData.modality}: w={impactData.attention_weight.toFixed(6)}</strong>
                </div>
              </div>
            </SaasCard>
          )}

          <CounterfactualCard data={cfData} mode={mode} />

          <WhatIfSimulator
            baseline={cfData.current_prediction}
            breakdown={breakdownFromState}
            featureDrivers={impactData.feature_drivers}
            mode={mode}
            simResult={simResult}
            simulating={simulating}
            simError={simError}
            onRunSimulation={(mods, feats) => void handleRunSimulation(mods, feats)}
            onResetSimulation={() => {
              setSimResult(null);
              setSimError(null);
            }}
          />

          <ConfidenceSimulator
            before={cfData.current_prediction}
            simResult={simResult}
            impacts={impactData.impacts}
            mode={mode}
            onQuickSimulateDrop={handleQuickDrop}
            simulating={simulating}
          />

          <ModalityExplorer impacts={impactData.impacts} mode={mode} />

          <FeatureImportanceChart bundles={impactData.feature_drivers} mode={mode} />

          <ReasoningTimeline
            steps={simResult?.timeline_steps ?? impactData.reasoning_timeline}
            mode={mode}
          />
        </>
      )}
    </div>
  );
}
