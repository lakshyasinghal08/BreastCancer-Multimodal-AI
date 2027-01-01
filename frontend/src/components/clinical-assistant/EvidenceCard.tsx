import type {
  AssistantEvidenceSection,
  AssistantMissingInfoRecommendation,
} from "../../types";

interface EvidenceCardProps {
  evidence: AssistantEvidenceSection;
  missingInfo: AssistantMissingInfoRecommendation;
}

export function EvidenceCard({ evidence, missingInfo }: EvidenceCardProps) {
  return (
    <div className="patients-split-grid">
      {/* Evidence Summary */}
      <div className="saas-card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.45rem", marginBottom: "0.55rem" }}>
          <h3 className="card-h" style={{ margin: 0, fontSize: "1rem" }}>
            Evidence Summary &amp; Attention Contributions
          </h3>
          {evidence.dominant_modality && (
            <span className="status-badge is-done">
              Top: {evidence.dominant_modality} ({evidence.dominant_influence_pct?.toFixed(1)}%)
            </span>
          )}
        </div>

        {evidence.top_contributing_factors.length === 0 ? (
          <div className="empty-state-box">No modality attention breakdown recorded for this report.</div>
        ) : (
          <div style={{ display: "grid", gap: "0.75rem" }}>
            {evidence.top_contributing_factors.map((f) => (
              <div key={f.modality_key} style={{ padding: "0.65rem 0.8rem", border: "1px solid #e2e8f0", borderRadius: "10px" }}>
                <div className="attention-bar-row" style={{ marginBottom: "0.35rem" }}>
                  <strong style={{ fontSize: "0.84rem" }}>{f.display_name}</strong>
                  <div className="attention-track">
                    <div
                      className="attention-fill"
                      style={{ width: `${Math.min(100, f.influence_pct)}%`, background: "#0f766e" }}
                    />
                  </div>
                  <span className="tabular-nums" style={{ fontWeight: 700, fontSize: "0.82rem", textAlign: "right" }}>
                    {f.influence_pct.toFixed(1)}%
                  </span>
                </div>
                <div style={{ display: "flex", flexWrap: "wrap", gap: "0.3rem" }}>
                  {f.key_drivers.map((drv) => (
                    <span
                      key={drv}
                      style={{
                        fontSize: "0.73rem",
                        background: "#f8fafc",
                        border: "1px solid #e2e8f0",
                        borderRadius: "6px",
                        padding: "0.18rem 0.48rem",
                        color: "#334155",
                      }}
                    >
                      {drv}
                    </span>
                  ))}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Missing Data Recommendation */}
      <div className="saas-card" style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", gap: "0.75rem" }}>
        <div>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.45rem", marginBottom: "0.55rem" }}>
            <h3 className="card-h" style={{ margin: 0, fontSize: "1rem" }}>
              What Additional Data Would Improve Confidence?
            </h3>
            <span className={`status-badge ${missingInfo.missing_modalities.length ? "is-created" : "is-done"}`}>
              {missingInfo.improvement_potential}
            </span>
          </div>

          <p style={{ margin: "0 0 0.75rem 0", fontSize: "0.84rem", color: "#334155", lineHeight: 1.55 }}>
            {missingInfo.summary_recommendation}
          </p>

          {missingInfo.recommended_additions.length > 0 ? (
            <div style={{ display: "grid", gap: "0.45rem" }}>
              {missingInfo.recommended_additions.map((rec) => (
                <div
                  key={rec}
                  style={{
                    padding: "0.58rem 0.75rem",
                    background: "#f8fafc",
                    borderLeft: "3px solid #0284c7",
                    borderRadius: "8px",
                    fontSize: "0.81rem",
                    color: "#1e293b",
                  }}
                >
                  {rec}
                </div>
              ))}
            </div>
          ) : (
            <div className="empty-state-box">All 7 diagnostic channels are active for this case.</div>
          )}
        </div>

        {missingInfo.missing_modalities.length > 0 && (
          <div style={{ fontSize: "0.76rem", color: "#64748b", borderTop: "1px solid #e2e8f0", paddingTop: "0.6rem" }}>
            <strong>Currently Excluded (0.0% Weight):</strong> {missingInfo.missing_modalities.join(", ")}
          </div>
        )}
      </div>
    </div>
  );
}
