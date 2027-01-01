import { useState } from "react";
import type { CounterfactualResponse } from "../../types";
import { InfoTooltip, StatusBadge } from "../ui";

export function CounterfactualCard({
  data,
  mode,
}: {
  data: CounterfactualResponse;
  mode: "clinician" | "researcher";
}) {
  const [expanded, setExpanded] = useState(true);
  const absDelta = Math.abs(data.confidence_change);

  return (
    <div className="saas-card" style={{ display: "flex", flexDirection: "column", gap: "0.95rem" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "0.75rem", flexWrap: "wrap" }}>
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: "0.45rem", flexWrap: "wrap" }}>
            <h3 style={{ margin: 0, fontSize: "1.06rem", color: "#0f172a" }}>
              Counterfactual Explanation Engine
            </h3>
            <StatusBadge tone={data.flips_prediction ? "warning" : "info"}>
              {data.flips_prediction ? "Decision Flip Found" : "Sensitivity Shift Tested"}
            </StatusBadge>
            <InfoTooltip
              text="Tests real alternative modality coalitions and biomarker shifts through the live PyTorch model to quantify decision robustness."
              label="About counterfactual analysis"
            />
          </div>
          <p style={{ margin: "0.25rem 0 0", fontSize: "0.82rem", color: "#64748b" }}>
            What input changes could have lowered or reversed the model&rsquo;s current prediction?
          </p>
        </div>

        <button
          type="button"
          className="btn btn-xs"
          onClick={() => setExpanded((prev) => !prev)}
          aria-expanded={expanded}
        >
          {expanded ? "Collapse Perturbations" : `Show ${data.important_factors.length} Tested Perturbations`}
        </button>
      </div>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(230px, 1fr))",
          gap: "0.8rem",
        }}
      >
        <div style={{ border: "1px solid #e2e8f0", borderRadius: 10, padding: "0.85rem", background: "#f8fafc" }}>
          <div style={{ fontSize: "0.71rem", fontWeight: 700, color: "#64748b", textTransform: "uppercase" }}>
            Current Model Prediction
          </div>
          <div style={{ fontSize: "1.08rem", fontWeight: 800, color: "#0f172a", marginTop: "0.2rem" }}>
            {data.current_prediction.prediction}
          </div>
          <div className="tabular-nums" style={{ fontSize: "0.82rem", color: "#334155", marginTop: "0.2rem" }}>
            Risk Probability: <strong>{data.current_prediction.confidence_pct.toFixed(1)}%</strong> &bull;{" "}
            {data.current_prediction.active_modalities.length} active inputs
          </div>
        </div>

        <div style={{ border: "1px solid #bfdbfe", borderRadius: 10, padding: "0.85rem", background: "#eff6ff" }}>
          <div style={{ fontSize: "0.71rem", fontWeight: 700, color: "#1d4ed8", textTransform: "uppercase" }}>
            Strongest Counterfactual Scenario
          </div>
          <div style={{ fontSize: "1.08rem", fontWeight: 800, color: "#1e3a8a", marginTop: "0.2rem" }}>
            {data.alternative_scenario.prediction}
          </div>
          <div className="tabular-nums" style={{ fontSize: "0.82rem", color: "#1e40af", marginTop: "0.2rem" }}>
            Alternative Probability: <strong>{data.alternative_scenario.confidence_pct.toFixed(1)}%</strong> (
            {data.confidence_change >= 0 ? "+" : ""}
            {data.confidence_change.toFixed(1)} pp)
          </div>
        </div>

        <div style={{ border: "1px solid #e2e8f0", borderRadius: 10, padding: "0.85rem", background: "#ffffff" }}>
          <div style={{ fontSize: "0.71rem", fontWeight: 700, color: "#64748b", textTransform: "uppercase" }}>
            Decision Boundary Robustness
          </div>
          <div className="tabular-nums" style={{ fontSize: "1.08rem", fontWeight: 800, color: "#0f4c81", marginTop: "0.2rem" }}>
            Margin {(data.decision_boundary_distance * 100).toFixed(1)} pp (Max &Delta; {absDelta.toFixed(1)} pp)
          </div>
          <div style={{ fontSize: "0.78rem", color: "#475569", marginTop: "0.2rem", lineHeight: 1.35 }}>
            {data.robustness_assessment}
          </div>
        </div>
      </div>

      <div
        style={{
          border: "1px solid #e2e8f0",
          background: "#ffffff",
          borderRadius: 10,
          padding: "0.85rem 1rem",
        }}
      >
        <div style={{ fontSize: "0.75rem", fontWeight: 700, color: "#0f4c81", marginBottom: "0.3rem" }}>
          {mode === "clinician" ? "Plain-English AI Behavior Summary" : "Researcher Boundary & Perturbation Audit"}
        </div>
        <p style={{ margin: 0, fontSize: "0.85rem", color: "#0f172a", lineHeight: 1.5 }}>
          {mode === "clinician" ? data.clinician_summary : data.researcher_detail}
        </p>
      </div>

      {expanded && data.important_factors.length > 0 && (
        <div style={{ display: "flex", flexDirection: "column", gap: "0.55rem" }}>
          <div style={{ fontSize: "0.8rem", fontWeight: 700, color: "#334155" }}>
            Verified Counterfactual Perturbations Ranked by Impact
          </div>
          {data.important_factors.map((factor, idx) => (
            <div
              key={`${factor.name}-${idx}`}
              style={{
                border: "1px solid #e2e8f0",
                borderRadius: 9,
                padding: "0.65rem 0.85rem",
                background: factor.flips_prediction ? "#fffbeb" : "#f8fafc",
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                gap: "0.75rem",
                flexWrap: "wrap",
              }}
            >
              <div style={{ flex: "1 1 280px" }}>
                <div style={{ display: "flex", alignItems: "center", gap: "0.4rem", flexWrap: "wrap" }}>
                  <span style={{ fontWeight: 700, fontSize: "0.84rem", color: "#0f172a" }}>
                    {factor.display_name}
                  </span>
                  <StatusBadge tone="neutral">{factor.factor_type}</StatusBadge>
                  {factor.flips_prediction && <StatusBadge tone="warning">Flips Outcome</StatusBadge>}
                </div>
                <p style={{ margin: "0.2rem 0 0", fontSize: "0.79rem", color: "#475569", lineHeight: 1.4 }}>
                  {factor.description}
                </p>
              </div>
              <div className="tabular-nums" style={{ textAlign: "right", minWidth: 120 }}>
                <div
                  style={{
                    fontWeight: 800,
                    fontSize: "0.95rem",
                    color: factor.confidence_delta_pct < 0 ? "#059669" : "#b45309",
                  }}
                >
                  {factor.confidence_delta_pct >= 0 ? "+" : ""}
                  {factor.confidence_delta_pct.toFixed(1)} pp
                </div>
                <div style={{ fontSize: "0.72rem", color: "#64748b" }}>
                  {factor.current_value} &rarr; {factor.counterfactual_value}
                </div>
              </div>
            </div>
          ))}
        </div>
      )}

      <div
        role="note"
        style={{
          fontSize: "0.76rem",
          color: "#64748b",
          background: "#f8fafc",
          padding: "0.5rem 0.75rem",
          borderRadius: 8,
          border: "1px solid #e2e8f0",
        }}
      >
        <strong>Safety Notice:</strong> {data.safety_notice}
      </div>
    </div>
  );
}
