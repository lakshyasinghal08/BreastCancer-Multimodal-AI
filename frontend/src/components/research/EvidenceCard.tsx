import type {
  AttentionWeightSummaryRow,
  PublicationEvidenceItem,
  StatisticalValidationRow,
  TimelinePhaseItem,
} from "../../types";
import { StatusBadge } from "../ui";

export function EvidenceCardSection({
  timeline,
  evidence,
  attentionWeights,
  statisticalValidation,
}: {
  timeline: TimelinePhaseItem[];
  evidence: PublicationEvidenceItem[];
  attentionWeights: AttentionWeightSummaryRow[];
  statisticalValidation: StatisticalValidationRow[];
}) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.35rem" }}>
      <div>
        <h4 style={{ margin: "0 0 0.65rem", fontSize: "0.96rem", color: "#0f172a" }}>
          Publication Evidence Summary (Research Gap &rarr; Method &rarr; Experimental Proof)
        </h4>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(290px, 1fr))", gap: "0.9rem" }}>
          {evidence.map((item) => (
            <div
              key={item.gap_id}
              style={{
                border: "1px solid #e2e8f0",
                borderRadius: 12,
                padding: "1rem",
                background: "#ffffff",
                display: "flex",
                flexDirection: "column",
                gap: "0.5rem",
              }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.4rem" }}>
                <StatusBadge tone="info">{item.gap_id}</StatusBadge>
                <span style={{ fontSize: "0.72rem", fontWeight: 700, color: "#475569" }}>{item.experiment_name}</span>
              </div>
              <div>
                <div style={{ fontSize: "0.72rem", fontWeight: 700, color: "#b91c1c", textTransform: "uppercase" }}>
                  Research Gap
                </div>
                <p style={{ margin: "0.15rem 0 0", fontSize: "0.8rem", color: "#334155", lineHeight: 1.4 }}>{item.research_gap}</p>
              </div>
              <div>
                <div style={{ fontSize: "0.72rem", fontWeight: 700, color: "#0f4c81", textTransform: "uppercase" }}>
                  MammoSense Solution
                </div>
                <p style={{ margin: "0.15rem 0 0", fontSize: "0.8rem", color: "#0f172a", lineHeight: 1.4 }}>{item.proposed_solution}</p>
              </div>
              <div style={{ background: "#f0fdf4", border: "1px solid #bbf7d0", borderRadius: 8, padding: "0.55rem 0.7rem" }}>
                <div style={{ fontSize: "0.71rem", fontWeight: 700, color: "#15803d", textTransform: "uppercase" }}>
                  Verified Quantitative Result
                </div>
                <p className="tabular-nums" style={{ margin: "0.15rem 0 0", fontSize: "0.78rem", color: "#14532d", lineHeight: 1.4 }}>
                  {item.verified_evidence}
                </p>
              </div>
              <p style={{ margin: 0, fontSize: "0.74rem", color: "#64748b", lineHeight: 1.38 }}>
                <strong>Scope / Honesty Note:</strong> {item.limitation_or_honesty_note}
              </p>
            </div>
          ))}
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(310px, 1fr))", gap: "1rem" }}>
        <div style={{ border: "1px solid #e2e8f0", borderRadius: 12, padding: "1rem", background: "#ffffff" }}>
          <h4 style={{ margin: "0 0 0.55rem", fontSize: "0.93rem", color: "#0f172a" }}>
            Strict Absent-Modality Masking Proof (w_absent == 0.0)
          </h4>
          <div style={{ overflowX: "auto" }}>
            <table className="data-table tabular-nums" style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.78rem" }}>
              <thead>
                <tr style={{ background: "#f8fafc", textAlign: "left" }}>
                  <th style={{ padding: "0.45rem 0.6rem" }}>Modality</th>
                  <th style={{ padding: "0.45rem 0.6rem" }}>Present Mean &plusmn; SD</th>
                  <th style={{ padding: "0.45rem 0.6rem" }}>Absent Max Weight</th>
                  <th style={{ padding: "0.45rem 0.6rem" }}>Verified</th>
                </tr>
              </thead>
              <tbody>
                {attentionWeights.map((wRow) => (
                  <tr key={wRow.modality} style={{ borderTop: "1px solid #e2e8f0" }}>
                    <td style={{ padding: "0.45rem 0.6rem", fontWeight: 600 }}>{wRow.modality}</td>
                    <td style={{ padding: "0.45rem 0.6rem" }}>
                      {(wRow.mean_weight_when_present ?? 0).toFixed(4)} &plusmn; {(wRow.sd_weight_when_present ?? 0).toFixed(4)} (n={wRow.n_present})
                    </td>
                    <td style={{ padding: "0.45rem 0.6rem", fontWeight: 700, color: "#059669" }}>
                      {(wRow.max_weight_when_absent ?? 0).toFixed(4)} (n={wRow.n_absent})
                    </td>
                    <td style={{ padding: "0.45rem 0.6rem" }}>
                      <StatusBadge tone={wRow.strict_zero_verified ? "success" : "warning"}>
                        {wRow.strict_zero_verified ? "Exact 0.0" : "Check"}
                      </StatusBadge>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div style={{ border: "1px solid #e2e8f0", borderRadius: 12, padding: "1rem", background: "#ffffff" }}>
          <h4 style={{ margin: "0 0 0.55rem", fontSize: "0.93rem", color: "#0f172a" }}>
            DeLong &amp; McNemar Statistical Tests (TCGA Paired OOF)
          </h4>
          <div style={{ overflowX: "auto" }}>
            <table className="data-table tabular-nums" style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.77rem" }}>
              <thead>
                <tr style={{ background: "#f8fafc", textAlign: "left" }}>
                  <th style={{ padding: "0.45rem 0.55rem" }}>Pairwise Test</th>
                  <th style={{ padding: "0.45rem 0.55rem" }}>&Delta;AUC</th>
                  <th style={{ padding: "0.45rem 0.55rem" }}>DeLong p</th>
                  <th style={{ padding: "0.45rem 0.55rem" }}>McNemar p</th>
                  <th style={{ padding: "0.45rem 0.55rem" }}>Wins/Losses</th>
                </tr>
              </thead>
              <tbody>
                {statisticalValidation.map((s) => (
                  <tr key={s.comparison} style={{ borderTop: "1px solid #e2e8f0" }}>
                    <td style={{ padding: "0.45rem 0.55rem", fontWeight: 600 }}>{s.comparison} (n={s.n_paired})</td>
                    <td style={{ padding: "0.45rem 0.55rem", color: s.delta_auc >= 0 ? "#059669" : "#b91c1c", fontWeight: 700 }}>
                      {s.delta_auc >= 0 ? "+" : ""}
                      {s.delta_auc.toFixed(4)}
                    </td>
                    <td style={{ padding: "0.45rem 0.55rem" }}>{s.delong_p_value.toFixed(4)}</td>
                    <td style={{ padding: "0.45rem 0.55rem" }}>{s.mcnemar_p_value.toFixed(4)}</td>
                    <td style={{ padding: "0.45rem 0.55rem" }}>
                      {s.proposed_wins_comparator_losses}W / {s.comparator_wins_proposed_losses}L
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div>
        <h4 style={{ margin: "0 0 0.65rem", fontSize: "0.96rem", color: "#0f172a" }}>
          End-to-End Experimental Engineering Timeline (Phases 1&ndash;8)
        </h4>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(230px, 1fr))", gap: "0.75rem" }}>
          {timeline.map((step) => (
            <div
              key={step.phase}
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
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span style={{ fontSize: "0.75rem", fontWeight: 800, color: "#0f4c81" }}>{step.phase}</span>
                <StatusBadge tone="success">{step.status}</StatusBadge>
              </div>
              <div style={{ fontSize: "0.83rem", fontWeight: 700, color: "#0f172a" }}>{step.title}</div>
              <p style={{ margin: 0, fontSize: "0.75rem", color: "#475569", lineHeight: 1.4 }}>{step.summary}</p>
              <div style={{ fontSize: "0.72rem", fontWeight: 700, color: "#059669", marginTop: "auto", paddingTop: "0.25rem" }}>
                {step.verified_metric}
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
