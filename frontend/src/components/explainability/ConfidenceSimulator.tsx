import type { CounterfactualScenarioState, ModalityImpactItem, SimulationResponse } from "../../types";
import { StatusBadge } from "../ui";

export function ConfidenceSimulator({
  before,
  simResult,
  impacts,
  mode,
  onQuickSimulateDrop,
  simulating,
}: {
  before: CounterfactualScenarioState;
  simResult: SimulationResponse | null;
  impacts: ModalityImpactItem[];
  mode: "clinician" | "researcher";
  onQuickSimulateDrop: (modalityKey: string) => void;
  simulating: boolean;
}) {
  const after = simResult?.after ?? null;
  const activeImpacts = impacts.filter((i) => i.present && i.leave_one_out_confidence_delta != null);

  return (
    <div className="saas-card" style={{ display: "flex", flexDirection: "column", gap: "0.95rem" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "0.75rem", flexWrap: "wrap" }}>
        <div>
          <h3 style={{ margin: 0, fontSize: "1.06rem", color: "#0f172a" }}>
            Prediction Confidence Simulator
          </h3>
          <p style={{ margin: "0.25rem 0 0", fontSize: "0.82rem", color: "#64748b" }}>
            Measures how confidence shifts when individual active scans or lab tests are removed from fusion.
          </p>
        </div>
        <StatusBadge tone="info">20-Pass MC Stability Tracking</StatusBadge>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))", gap: "0.75rem", alignItems: "center" }}>
        <div style={{ border: "1px solid #e2e8f0", borderRadius: 10, padding: "0.85rem", background: "#f8fafc" }}>
          <div style={{ fontSize: "0.7rem", fontWeight: 700, color: "#64748b", textTransform: "uppercase" }}>
            Original Confidence
          </div>
          <div className="tabular-nums" style={{ fontSize: "1.45rem", fontWeight: 800, color: "#0f172a" }}>
            {before.confidence_pct.toFixed(1)}%
          </div>
          <div style={{ fontSize: "0.75rem", color: "#475569" }}>
            Agreement {before.agreement_pct.toFixed(0)}% (&sigma;={before.mc_std.toFixed(3)})
          </div>
        </div>

        <div style={{ border: "1px solid #bfdbfe", borderRadius: 10, padding: "0.85rem", background: "#eff6ff" }}>
          <div style={{ fontSize: "0.7rem", fontWeight: 700, color: "#1d4ed8", textTransform: "uppercase" }}>
            Simulated Confidence
          </div>
          <div className="tabular-nums" style={{ fontSize: "1.45rem", fontWeight: 800, color: "#1e3a8a" }}>
            {after ? `${after.confidence_pct.toFixed(1)}%` : "Run Drop Below"}
          </div>
          <div style={{ fontSize: "0.75rem", color: "#1e40af" }}>
            {after
              ? `Agreement ${after.agreement_pct.toFixed(0)}% (σ=${after.mc_std.toFixed(3)})`
              : "Click any modality drop button to test live"}
          </div>
        </div>

        <div style={{ border: "1px solid #e2e8f0", borderRadius: 10, padding: "0.85rem", background: "#ffffff" }}>
          <div style={{ fontSize: "0.7rem", fontWeight: 700, color: "#64748b", textTransform: "uppercase" }}>
            Confidence Difference
          </div>
          <div
            className="tabular-nums"
            style={{
              fontSize: "1.45rem",
              fontWeight: 800,
              color: !simResult ? "#64748b" : simResult.difference < 0 ? "#059669" : "#b45309",
            }}
          >
            {simResult ? `${simResult.difference >= 0 ? "+" : ""}${simResult.difference.toFixed(1)}%` : "0.0%"}
          </div>
          <div style={{ fontSize: "0.75rem", color: "#475569" }}>
            {simResult
              ? simResult.difference < 0
                ? "Confidence reduction shows the omitted data provided strong supporting signal."
                : simResult.difference > 0
                  ? "Omitting that modality raised probability because it tempered the dominant signal."
                  : "No meaningful change — strong consensus in remaining modalities."
              : "Leave-one-out sensitivities summarized below."}
          </div>
        </div>
      </div>

      {activeImpacts.length > 0 && (
        <div style={{ display: "flex", flexWrap: "wrap", gap: "0.55rem", alignItems: "center" }}>
          <span style={{ fontSize: "0.78rem", fontWeight: 700, color: "#334155" }}>One-Click Modality Drop Check:</span>
          {activeImpacts.map((imp) => {
            const delta = imp.leave_one_out_confidence_delta ?? 0;
            return (
              <button
                key={imp.modality}
                type="button"
                className="btn btn-xs"
                disabled={simulating}
                onClick={() => onQuickSimulateDrop(imp.modality)}
                title={mode === "clinician" ? imp.plain_explanation : imp.researcher_detail}
              >
                Without {imp.display_name}:{" "}
                <strong className="tabular-nums" style={{ color: delta < 0 ? "#059669" : "#b45309" }}>
                  {delta >= 0 ? "+" : ""}
                  {delta.toFixed(1)}%
                </strong>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
