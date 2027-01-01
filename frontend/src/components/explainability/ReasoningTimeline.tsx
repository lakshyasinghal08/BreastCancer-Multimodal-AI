import type { ReasoningStepItem } from "../../types";
import { StatusBadge } from "../ui";

export function ReasoningTimeline({
  steps,
  mode,
}: {
  steps: ReasoningStepItem[];
  mode: "clinician" | "researcher";
}) {
  return (
    <div className="saas-card" style={{ display: "flex", flexDirection: "column", gap: "0.9rem" }}>
      <div>
        <h3 style={{ margin: 0, fontSize: "1.06rem", color: "#0f172a" }}>
          Clinical Reasoning Pipeline Timeline
        </h3>
        <p style={{ margin: "0.25rem 0 0", fontSize: "0.82rem", color: "#64748b" }}>
          {mode === "clinician"
            ? "Step-by-step trace showing how raw scans and records become a calibrated recommendation."
            : "End-to-end execution stages from M_i mask ingestion through gated fusion, TemperatureScaler, and XAI attribution."}
        </p>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: "0.75rem" }}>
        {steps.map((s) => (
          <div
            key={s.step_number}
            style={{
              border: "1px solid #e2e8f0",
              borderRadius: 10,
              padding: "0.8rem 0.9rem",
              background: "#ffffff",
              display: "flex",
              flexDirection: "column",
              gap: "0.35rem",
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.4rem" }}>
              <span style={{ fontSize: "0.72rem", fontWeight: 800, color: "#0f4c81", textTransform: "uppercase" }}>
                Step {s.step_number} &middot; {s.stage}
              </span>
              <StatusBadge tone="info">{s.metric_badge}</StatusBadge>
            </div>
            <div style={{ fontSize: "0.84rem", fontWeight: 700, color: "#0f172a" }}>{s.title}</div>
            <p style={{ margin: 0, fontSize: "0.78rem", color: "#475569", lineHeight: 1.42 }}>
              {mode === "clinician" ? s.clinician_description : s.researcher_description}
            </p>
          </div>
        ))}
      </div>
    </div>
  );
}
