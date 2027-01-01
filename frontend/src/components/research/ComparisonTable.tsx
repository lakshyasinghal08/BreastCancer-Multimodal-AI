import type {
  EfficiencyBenchmarkRow,
  MultimodalComparisonRow,
  UnimodalBenchmarkRow,
} from "../../types";
import { StatusBadge } from "../ui";

export function ComparisonTable({
  multimodalModels,
  unimodalModels,
  efficiencyBenchmarks,
  highlights,
}: {
  multimodalModels: MultimodalComparisonRow[];
  unimodalModels: UnimodalBenchmarkRow[];
  efficiencyBenchmarks: EfficiencyBenchmarkRow[];
  highlights: Record<string, string>;
}) {
  const maxLatency = Math.max(...efficiencyBenchmarks.map((e) => e.cpu_mean_ms), 1);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: "0.75rem" }}>
        {Object.entries(highlights).map(([k, v]) => (
          <div key={k} style={{ border: "1px solid #e2e8f0", borderRadius: 10, padding: "0.75rem 0.9rem", background: "#f8fafc" }}>
            <div style={{ fontSize: "0.7rem", fontWeight: 700, color: "#64748b", textTransform: "uppercase" }}>
              {k.replace(/_/g, " ")}
            </div>
            <div style={{ fontSize: "0.84rem", fontWeight: 600, color: "#0f172a", marginTop: "0.25rem" }}>{v}</div>
          </div>
        ))}
      </div>

      <div>
        <h4 style={{ margin: "0 0 0.55rem", fontSize: "0.95rem", color: "#0f172a" }}>
          Multimodal Fusion Comparison (TCGA-BRCA 5-Fold Patient-Disjoint CV)
        </h4>
        <div style={{ overflowX: "auto", border: "1px solid #e2e8f0", borderRadius: 10 }}>
          <table className="data-table tabular-nums" style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.81rem" }}>
            <thead>
              <tr style={{ background: "#f8fafc", textAlign: "left" }}>
                <th style={{ padding: "0.6rem 0.75rem" }}>Architecture</th>
                <th style={{ padding: "0.6rem 0.75rem" }}>CV ROC-AUC (Mean &plusmn; SD)</th>
                <th style={{ padding: "0.6rem 0.75rem" }}>OOF ROC-AUC (95% CI)</th>
                <th style={{ padding: "0.6rem 0.75rem" }}>OOF PR-AUC</th>
                <th style={{ padding: "0.6rem 0.75rem" }}>Accuracy</th>
                <th style={{ padding: "0.6rem 0.75rem" }}>F1</th>
                <th style={{ padding: "0.6rem 0.75rem" }}>Temp ECE</th>
                <th style={{ padding: "0.6rem 0.75rem" }}>Params / Size</th>
              </tr>
            </thead>
            <tbody>
              {multimodalModels.map((m) => {
                const isProposed = m.arch === "proposed_7mod";
                return (
                  <tr
                    key={m.arch}
                    style={{
                      borderTop: "1px solid #e2e8f0",
                      background: isProposed ? "#f0f9ff" : "#ffffff",
                      fontWeight: isProposed ? 600 : 400,
                    }}
                  >
                    <td style={{ padding: "0.6rem 0.75rem", color: "#0f172a" }}>
                      {m.model} {isProposed && <StatusBadge tone="info">Proposed</StatusBadge>}
                    </td>
                    <td style={{ padding: "0.6rem 0.75rem" }}>
                      {m.cv_roc_auc_mean.toFixed(4)} &plusmn; {m.cv_roc_auc_sd.toFixed(4)}
                    </td>
                    <td style={{ padding: "0.6rem 0.75rem" }}>
                      {m.oof_roc_auc.toFixed(4)} {m.oof_roc_auc_95ci}
                    </td>
                    <td style={{ padding: "0.6rem 0.75rem" }}>{m.oof_pr_auc.toFixed(4)}</td>
                    <td style={{ padding: "0.6rem 0.75rem" }}>{(m.oof_accuracy * 100).toFixed(2)}%</td>
                    <td style={{ padding: "0.6rem 0.75rem" }}>{m.oof_f1.toFixed(4)}</td>
                    <td style={{ padding: "0.6rem 0.75rem" }}>{m.oof_ece_temp_scaled.toFixed(4)}</td>
                    <td style={{ padding: "0.6rem 0.75rem" }}>
                      {m.total_parameters.toLocaleString()} ({m.weight_memory_mb.toFixed(3)} MB)
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      <div>
        <h4 style={{ margin: "0 0 0.55rem", fontSize: "0.95rem", color: "#0f172a" }}>
          Unimodal Expert Benchmarks (Track A/B Screening & TCGA CV Baselines)
        </h4>
        <div style={{ overflowX: "auto", border: "1px solid #e2e8f0", borderRadius: 10 }}>
          <table className="data-table tabular-nums" style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.8rem" }}>
            <thead>
              <tr style={{ background: "#f8fafc", textAlign: "left" }}>
                <th style={{ padding: "0.55rem 0.75rem" }}>Expert Model</th>
                <th style={{ padding: "0.55rem 0.75rem" }}>Protocol / Cohort</th>
                <th style={{ padding: "0.55rem 0.75rem" }}>n</th>
                <th style={{ padding: "0.55rem 0.75rem" }}>Accuracy</th>
                <th style={{ padding: "0.55rem 0.75rem" }}>Precision</th>
                <th style={{ padding: "0.55rem 0.75rem" }}>Recall</th>
                <th style={{ padding: "0.55rem 0.75rem" }}>F1</th>
                <th style={{ padding: "0.55rem 0.75rem" }}>ROC-AUC</th>
                <th style={{ padding: "0.55rem 0.75rem" }}>ECE</th>
              </tr>
            </thead>
            <tbody>
              {unimodalModels.map((u) => (
                <tr key={u.model_id} style={{ borderTop: "1px solid #e2e8f0", background: "#ffffff" }}>
                  <td style={{ padding: "0.55rem 0.75rem", fontWeight: 600, color: "#0f172a" }}>{u.display_name}</td>
                  <td style={{ padding: "0.55rem 0.75rem", color: "#475569" }}>{u.cohort}</td>
                  <td style={{ padding: "0.55rem 0.75rem" }}>{u.n_eval}</td>
                  <td style={{ padding: "0.55rem 0.75rem" }}>{(u.accuracy * 100).toFixed(1)}%</td>
                  <td style={{ padding: "0.55rem 0.75rem" }}>{(u.precision * 100).toFixed(1)}%</td>
                  <td style={{ padding: "0.55rem 0.75rem" }}>{(u.recall_sensitivity * 100).toFixed(1)}%</td>
                  <td style={{ padding: "0.55rem 0.75rem" }}>{u.f1_score.toFixed(4)}</td>
                  <td style={{ padding: "0.55rem 0.75rem", fontWeight: 700, color: "#0f4c81" }}>{u.roc_auc.toFixed(4)}</td>
                  <td style={{ padding: "0.55rem 0.75rem" }}>{u.ece.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem", marginBottom: "0.55rem" }}>
          <h4 style={{ margin: 0, fontSize: "0.95rem", color: "#0f172a" }}>
            Detached Computational Efficiency Profiling (Objective 4)
          </h4>
          <StatusBadge tone="neutral">GPU Latency: N/A (CPU-only host)</StatusBadge>
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: "0.7rem" }}>
          {efficiencyBenchmarks.map((e) => (
            <div
              key={`${e.family}-${e.component}`}
              style={{ border: "1px solid #e2e8f0", borderRadius: 10, padding: "0.75rem 0.85rem", background: "#ffffff" }}
            >
              <div style={{ display: "flex", justifyContent: "space-between", gap: "0.4rem", alignItems: "baseline" }}>
                <span style={{ fontSize: "0.82rem", fontWeight: 700, color: "#0f172a" }}>{e.component}</span>
                <span className="tabular-nums" style={{ fontSize: "0.75rem", fontWeight: 700, color: "#0f4c81" }}>
                  {e.cpu_mean_ms.toFixed(2)} ms
                </span>
              </div>
              <div style={{ fontSize: "0.73rem", color: "#64748b", margin: "0.2rem 0 0.45rem" }}>
                {e.params_m.toFixed(4)}M params &bull; {e.weight_mb.toFixed(3)} MB &bull; p95 {e.cpu_p95_ms.toFixed(2)} ms
                {e.mflops != null ? ` • ${e.mflops.toFixed(2)} MFLOPs` : ""}
              </div>
              <div style={{ height: 6, background: "#f1f5f9", borderRadius: 99, overflow: "hidden" }}>
                <div
                  style={{
                    height: "100%",
                    width: `${Math.max(4, Math.min(100, (e.cpu_mean_ms / maxLatency) * 100))}%`,
                    background: e.family === "Multimodal" ? "#0f4c81" : "#64748b",
                    borderRadius: 99,
                  }}
                />
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
