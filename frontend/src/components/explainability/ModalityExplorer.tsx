import { useState } from "react";
import type { ModalityImpactItem } from "../../types";
import { StatusBadge } from "../ui";

export function ModalityExplorer({
  impacts,
  mode,
}: {
  impacts: ModalityImpactItem[];
  mode: "clinician" | "researcher";
}) {
  const defaultKey = impacts.find((i) => i.present)?.modality ?? impacts[0]?.modality ?? "";
  const [selectedKey, setSelectedKey] = useState<string>(defaultKey);

  const selected = impacts.find((i) => i.modality === selectedKey) ?? impacts[0];

  return (
    <div className="saas-card" style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
      <div>
        <h3 style={{ margin: 0, fontSize: "1.06rem", color: "#0f172a" }}>
          Interactive Modality Contribution Explorer
        </h3>
        <p style={{ margin: "0.25rem 0 0", fontSize: "0.82rem", color: "#64748b" }}>
          Click any modality bar to inspect its learned attention weight, leave-one-out sensitivity, and availability status.
        </p>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(290px, 1fr))", gap: "1rem" }}>
        <div style={{ display: "flex", flexDirection: "column", gap: "0.55rem" }}>
          {impacts.map((item) => {
            const isSelected = selected?.modality === item.modality;
            return (
              <button
                key={item.modality}
                type="button"
                onClick={() => setSelectedKey(item.modality)}
                style={{
                  textAlign: "left",
                  border: `1px solid ${isSelected ? "#0f4c81" : "#e2e8f0"}`,
                  borderRadius: 10,
                  padding: "0.6rem 0.8rem",
                  background: isSelected ? "#f0f9ff" : "#ffffff",
                  cursor: "pointer",
                  transition: "border-color 0.15s ease, background 0.15s ease",
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
                  <span style={{ fontWeight: 700, fontSize: "0.83rem", color: item.present ? "#0f172a" : "#64748b" }}>
                    {item.display_name}
                  </span>
                  <span className="tabular-nums" style={{ fontWeight: 800, fontSize: "0.82rem", color: item.present ? "#0f4c81" : "#94a3b8" }}>
                    {item.importance.toFixed(1)}%
                  </span>
                </div>
                <div style={{ height: 8, background: "#f1f5f9", borderRadius: 99, overflow: "hidden" }}>
                  <div
                    style={{
                      width: `${item.present ? Math.max(3, Math.min(100, item.importance)) : 0}%`,
                      height: "100%",
                      background: item.present ? "#0f4c81" : "#cbd5e1",
                      borderRadius: 99,
                      transition: "width 0.25s ease",
                    }}
                  />
                </div>
              </button>
            );
          })}
        </div>

        {selected && (
          <div
            style={{
              border: "1px solid #e2e8f0",
              borderRadius: 12,
              padding: "1rem",
              background: "#f8fafc",
              display: "flex",
              flexDirection: "column",
              gap: "0.65rem",
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.4rem" }}>
              <span style={{ fontSize: "0.96rem", fontWeight: 800, color: "#0f172a" }}>{selected.display_name}</span>
              <StatusBadge tone={selected.present ? "success" : "neutral"}>
                {selected.present ? "Provided & Active" : "Missing (Masked to 0%)"}
              </StatusBadge>
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.6rem" }}>
              <div style={{ background: "#ffffff", border: "1px solid #e2e8f0", borderRadius: 8, padding: "0.55rem 0.7rem" }}>
                <div style={{ fontSize: "0.7rem", color: "#64748b", fontWeight: 700 }}>Contribution Share</div>
                <div className="tabular-nums" style={{ fontSize: "1.1rem", fontWeight: 800, color: "#0f4c81" }}>
                  {selected.importance.toFixed(1)}%
                </div>
              </div>
              <div style={{ background: "#ffffff", border: "1px solid #e2e8f0", borderRadius: 8, padding: "0.55rem 0.7rem" }}>
                <div style={{ fontSize: "0.7rem", color: "#64748b", fontWeight: 700 }}>
                  {mode === "researcher" ? "Softmax Attention Weight" : "Leave-One-Out Sensitivity"}
                </div>
                <div className="tabular-nums" style={{ fontSize: "1.1rem", fontWeight: 800, color: "#0f172a" }}>
                  {mode === "researcher"
                    ? selected.attention_weight.toFixed(6)
                    : selected.leave_one_out_confidence_delta != null
                      ? `${selected.leave_one_out_confidence_delta >= 0 ? "+" : ""}${selected.leave_one_out_confidence_delta.toFixed(1)} pp`
                      : "Baseline Only"}
                </div>
              </div>
            </div>

            <p style={{ margin: 0, fontSize: "0.83rem", color: "#334155", lineHeight: 1.5 }}>
              {mode === "clinician" ? selected.plain_explanation : selected.researcher_detail}
            </p>

            <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
              <StatusBadge tone="info">Source: {selected.source_type}</StatusBadge>
              <StatusBadge tone={selected.xai_available ? "success" : "neutral"}>
                {selected.xai_available ? "Local XAI Extracted" : "Masked / Latent Slot"}
              </StatusBadge>
              {selected.flips_if_removed && <StatusBadge tone="warning">Removing Flips Class</StatusBadge>}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
