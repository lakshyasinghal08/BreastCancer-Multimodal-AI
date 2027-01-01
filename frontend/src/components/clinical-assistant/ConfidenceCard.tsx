import type { AssistantConfidenceAnalysis } from "../../types";

interface ConfidenceCardProps {
  analysis: AssistantConfidenceAnalysis;
}

const GRADE_STYLE: Record<string, { bg: string; border: string; text: string }> = {
  A: { bg: "#dcfce7", border: "#86efac", text: "#166534" },
  B: { bg: "#dbeafe", border: "#93c5fd", text: "#1e40af" },
  C: { bg: "#fef3c7", border: "#fcd34d", text: "#92400e" },
  D: { bg: "#fee2e2", border: "#fca5a5", text: "#991b1b" },
};

export function ConfidenceCard({ analysis }: ConfidenceCardProps) {
  const gStyle = GRADE_STYLE[analysis.overall_reliability_grade] ?? GRADE_STYLE.C;

  return (
    <div className="saas-card" aria-label="Clinical Trust and Reliability Assessment">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem", marginBottom: "0.85rem" }}>
        <div>
          <h3 className="card-h" style={{ margin: 0, fontSize: "1rem" }}>
            Reliability Assessment &amp; Combined Clinical Trust Score
          </h3>
          <p className="card-sub" style={{ margin: "0.2rem 0 0" }}>
            Presentation trust indicator uniting calibrated conviction, MC stability, modality completeness &amp; XAI coverage.
          </p>
        </div>

        <div
          style={{
            display: "inline-flex",
            alignItems: "center",
            gap: "0.55rem",
            padding: "0.45rem 0.9rem",
            borderRadius: "12px",
            background: gStyle.bg,
            border: `1.5px solid ${gStyle.border}`,
            color: gStyle.text,
          }}
        >
          <span style={{ fontSize: "0.74rem", fontWeight: 700, textTransform: "uppercase" }}>Overall Reliability</span>
          <strong className="tabular-nums" style={{ fontSize: "1.35rem", fontWeight: 900 }}>
            {analysis.overall_reliability_grade}
          </strong>
        </div>
      </div>

      <div className="grid-4" style={{ gap: "0.75rem", marginBottom: "0.75rem" }}>
        <div style={{ padding: "0.7rem 0.85rem", background: "#f8fafc", borderRadius: "10px", border: "1px solid #e2e8f0" }}>
          <div style={{ fontSize: "0.72rem", color: "#64748b", fontWeight: 700 }}>AI CONFIDENCE</div>
          <div className="tabular-nums" style={{ fontSize: "1.2rem", fontWeight: 800, color: "#0f172a", marginTop: "0.2rem" }}>
            {analysis.ai_confidence_pct.toFixed(1)}%
          </div>
          <div style={{ fontSize: "0.73rem", color: "#475569" }}>Calibrated decision conviction</div>
        </div>

        <div style={{ padding: "0.7rem 0.85rem", background: "#f8fafc", borderRadius: "10px", border: "1px solid #e2e8f0" }}>
          <div style={{ fontSize: "0.72rem", color: "#64748b", fontWeight: 700 }}>MODEL STABILITY</div>
          <div style={{ fontSize: "1.2rem", fontWeight: 800, color: "#0f172a", marginTop: "0.2rem" }}>
            {analysis.model_stability}
          </div>
          <div className="tabular-nums" style={{ fontSize: "0.73rem", color: "#475569" }}>
            {analysis.mc_agreement_pct.toFixed(0)}% MC agreement (σ={analysis.mc_uncertainty_std.toFixed(3)})
          </div>
        </div>

        <div style={{ padding: "0.7rem 0.85rem", background: "#f8fafc", borderRadius: "10px", border: "1px solid #e2e8f0" }}>
          <div style={{ fontSize: "0.72rem", color: "#64748b", fontWeight: 700 }}>DATA COMPLETENESS</div>
          <div className="tabular-nums" style={{ fontSize: "1.2rem", fontWeight: 800, color: "#0f172a", marginTop: "0.2rem" }}>
            {analysis.data_completeness_pct.toFixed(0)}%
          </div>
          <div style={{ fontSize: "0.73rem", color: "#475569" }}>
            {analysis.active_modality_count} of {analysis.total_modality_slots} modality slots active
          </div>
        </div>

        <div style={{ padding: "0.7rem 0.85rem", background: "#f8fafc", borderRadius: "10px", border: "1px solid #e2e8f0" }}>
          <div style={{ fontSize: "0.72rem", color: "#64748b", fontWeight: 700 }}>EXPLAINABILITY</div>
          <div className="tabular-nums" style={{ fontSize: "1.2rem", fontWeight: 800, color: "#0f172a", marginTop: "0.2rem" }}>
            {analysis.explainability_score_pct.toFixed(0)}%
          </div>
          <div style={{ fontSize: "0.73rem", color: "#475569" }}>Attention + Grad-CAM / SHAP</div>
        </div>
      </div>

      <p style={{ margin: 0, fontSize: "0.8rem", color: "#475569" }}>{analysis.reliability_rationale}</p>
    </div>
  );
}
