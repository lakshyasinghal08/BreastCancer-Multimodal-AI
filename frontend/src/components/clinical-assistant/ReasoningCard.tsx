import { useState } from "react";
import type {
  AssistantPredictionSummary,
  AssistantReasoningSection,
} from "../../types";

interface ReasoningCardProps {
  predictionSummary: AssistantPredictionSummary;
  reasoning: AssistantReasoningSection;
  narrative: string;
  reviewPoints: string[];
}

export function ReasoningCard({
  predictionSummary,
  reasoning,
  narrative,
  reviewPoints,
}: ReasoningCardProps) {
  const [showCounter, setShowCounter] = useState(true);

  return (
    <div style={{ display: "grid", gap: "1rem" }}>
      {/* Insight Card 1: Prediction Insight */}
      <div className="saas-card" style={{ borderLeft: "4px solid #0f172a" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem", marginBottom: "0.55rem" }}>
          <h3 className="card-h" style={{ margin: 0, fontSize: "1.02rem" }}>
            Prediction Insight &amp; AI Clinical Summary
          </h3>
          <span className={`triage-badge ${predictionSummary.triage_code}`}>
            {predictionSummary.risk_level}
          </span>
        </div>

        <div className="grid-3" style={{ gap: "0.75rem", marginBottom: "0.85rem" }}>
          <div style={{ padding: "0.65rem 0.8rem", background: "#f8fafc", borderRadius: "10px", border: "1px solid #e2e8f0" }}>
            <div style={{ fontSize: "0.72rem", color: "#64748b", fontWeight: 700, textTransform: "uppercase" }}>Prediction</div>
            <div style={{ fontSize: "0.95rem", fontWeight: 800, color: "#0f172a", marginTop: "0.15rem" }}>
              {predictionSummary.prediction}
            </div>
          </div>
          <div style={{ padding: "0.65rem 0.8rem", background: "#f8fafc", borderRadius: "10px", border: "1px solid #e2e8f0" }}>
            <div style={{ fontSize: "0.72rem", color: "#64748b", fontWeight: 700, textTransform: "uppercase" }}>Calibrated Probability</div>
            <div className="tabular-nums" style={{ fontSize: "0.95rem", fontWeight: 800, color: "#0f172a", marginTop: "0.15rem" }}>
              {predictionSummary.confidence_pct.toFixed(1)}%
            </div>
          </div>
          <div style={{ padding: "0.65rem 0.8rem", background: "#f8fafc", borderRadius: "10px", border: "1px solid #e2e8f0" }}>
            <div style={{ fontSize: "0.72rem", color: "#64748b", fontWeight: 700, textTransform: "uppercase" }}>Clinical Triage</div>
            <div style={{ fontSize: "0.86rem", fontWeight: 700, color: "#0f172a", marginTop: "0.15rem" }}>
              {predictionSummary.triage_tier}
            </div>
          </div>
        </div>

        <div
          style={{
            whiteSpace: "pre-line",
            fontSize: "0.86rem",
            color: "#1e293b",
            lineHeight: 1.55,
            background: "#f8fafc",
            borderRadius: "10px",
            padding: "0.85rem 1rem",
            border: "1px solid #e2e8f0",
          }}
        >
          {narrative}
        </div>
      </div>

      {/* Insight Card 2: Structured Clinical Reasoning & Recommended Review */}
      <div className="patients-split-grid">
        <div className="saas-card">
          <h3 className="card-h" style={{ fontSize: "1rem" }}>Structured Clinical Reasoning</h3>
          <div style={{ display: "grid", gap: "0.55rem", fontSize: "0.83rem", color: "#334155" }}>
            <div>
              <strong>Patient Profile:</strong> {reasoning.patient_profile_summary}
            </div>
            <div>
              <strong>Available Information:</strong>{" "}
              {reasoning.available_information.length ? reasoning.available_information.join(", ") : "None"}
            </div>
            <div>
              <strong>Missing Information:</strong>{" "}
              {reasoning.missing_information_list.length ? reasoning.missing_information_list.join(", ") : "None"}
            </div>
            <div>
              <strong>Prediction Interpretation:</strong> {reasoning.prediction_interpretation}
            </div>
            <div>
              <strong>Confidence Interpretation:</strong> {reasoning.confidence_interpretation}
            </div>
            <div>
              <strong>Main Contributing Factors:</strong>{" "}
              {reasoning.main_contributing_factors.length ? reasoning.main_contributing_factors.join(" • ") : "Balanced"}
            </div>
          </div>
        </div>

        <div className="saas-card" style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", gap: "0.75rem" }}>
          <div>
            <h3 className="card-h" style={{ fontSize: "1rem" }}>Recommended Clinician Review</h3>
            <ul style={{ margin: "0.35rem 0 0", paddingLeft: "1.1rem", fontSize: "0.83rem", color: "#334155", display: "grid", gap: "0.45rem" }}>
              {reviewPoints.map((pt) => (
                <li key={pt}>{pt}</li>
              ))}
            </ul>
          </div>

          <div style={{ borderTop: "1px solid #e2e8f0", paddingTop: "0.7rem" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.5rem" }}>
              <strong style={{ fontSize: "0.84rem", color: "#0f172a" }}>
                Counter-Evidence ({reasoning.counter_evidence_title})
              </strong>
              <button
                type="button"
                className="btn btn-xs"
                aria-expanded={showCounter}
                onClick={() => setShowCounter((prev) => !prev)}
              >
                {showCounter ? "Collapse" : "Expand"}
              </button>
            </div>
            {showCounter && (
              <p style={{ margin: "0.45rem 0 0", fontSize: "0.81rem", color: "#475569", lineHeight: 1.5 }}>
                {reasoning.counter_evidence_explanation}
              </p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
