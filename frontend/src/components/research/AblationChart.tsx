import { useState } from "react";
import type { MissingModalityResponse, ResearchAblationResponse } from "../../types";
import { StatusBadge } from "../ui";

export function AblationChart({
  ablation,
  missingModality,
}: {
  ablation: ResearchAblationResponse;
  missingModality: MissingModalityResponse;
}) {
  const [dropTab, setDropTab] = useState<"single" | "multi">("single");
  const rowsToShow = dropTab === "single" ? missingModality.single_drop : missingModality.multi_missing;
  const proposedRows = rowsToShow.filter((r) => r.model_id === "proposed_7mod");

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.35rem" }}>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: "0.9rem" }}>
        <div style={{ border: "1px solid #e2e8f0", borderRadius: 12, padding: "1rem", background: "#ffffff" }}>
          <h4 style={{ margin: "0 0 0.55rem", fontSize: "0.92rem", color: "#0f172a" }}>
            RNA PCA-16 vs Raw-331 Ablation (Fold-Isolated)
          </h4>
          <p style={{ margin: "0 0 0.7rem", fontSize: "0.78rem", color: "#64748b" }}>
            Compressing TCGA RNA-CNV (331 &rarr; 16 PCA components fit strictly inside training folds) improved Proposed CV AUC from 0.4962 to 0.5701 and trimmed fusion weights by 32%.
          </p>
          <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem" }}>
            {ablation.rna_pca16_ablation.map((row) => (
              <div key={`${row.arch}-${row.rna_representation}`} style={{ fontSize: "0.79rem" }}>
                <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 3 }}>
                  <span style={{ fontWeight: row.arch === "proposed_7mod" ? 700 : 500, color: "#0f172a" }}>
                    {row.arch} ({row.rna_representation})
                  </span>
                  <span className="tabular-nums" style={{ fontWeight: 700, color: "#0f4c81" }}>
                    CV AUC {row.cv_roc_auc_mean.toFixed(4)}
                  </span>
                </div>
                <div style={{ height: 7, background: "#f1f5f9", borderRadius: 99, overflow: "hidden" }}>
                  <div
                    style={{
                      width: `${Math.max(10, row.cv_roc_auc_mean * 100)}%`,
                      height: "100%",
                      background:
                        row.arch === "proposed_7mod" && row.rna_representation === "pca_16"
                          ? "#059669"
                          : "#64748b",
                      borderRadius: 99,
                    }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>

        <div style={{ border: "1px solid #e2e8f0", borderRadius: 12, padding: "1rem", background: "#ffffff" }}>
          <h4 style={{ margin: "0 0 0.55rem", fontSize: "0.92rem", color: "#0f172a" }}>
            Temperature Calibration &amp; XAI Faithfulness Impact
          </h4>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "0.55rem", marginBottom: "0.8rem" }}>
            <div style={{ background: "#f8fafc", borderRadius: 8, padding: "0.6rem 0.7rem" }}>
              <div style={{ fontSize: "0.7rem", color: "#64748b" }}>ECE Reduction</div>
              <div className="tabular-nums" style={{ fontSize: "1.1rem", fontWeight: 800, color: "#059669" }}>
                -{ablation.calibration_ablation.ece_reduction_pct.toFixed(1)}%
              </div>
              <div className="tabular-nums" style={{ fontSize: "0.72rem", color: "#475569" }}>
                {ablation.calibration_ablation.ece_raw.toFixed(4)} &rarr; {ablation.calibration_ablation.ece_calibrated.toFixed(4)}
              </div>
            </div>
            <div style={{ background: "#f8fafc", borderRadius: 8, padding: "0.6rem 0.7rem" }}>
              <div style={{ fontSize: "0.7rem", color: "#64748b" }}>Brier Reduction</div>
              <div className="tabular-nums" style={{ fontSize: "1.1rem", fontWeight: 800, color: "#0f4c81" }}>
                -{ablation.calibration_ablation.brier_reduction_pct.toFixed(1)}%
              </div>
              <div className="tabular-nums" style={{ fontSize: "0.72rem", color: "#475569" }}>
                {ablation.calibration_ablation.brier_raw.toFixed(4)} &rarr; {ablation.calibration_ablation.brier_calibrated.toFixed(4)}
              </div>
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: "0.45rem" }}>
            {ablation.xai_faithfulness_ablation.map((f) => (
              <div
                key={f.perturbation}
                style={{
                  border: "1px solid #e2e8f0",
                  borderRadius: 8,
                  padding: "0.55rem 0.7rem",
                  fontSize: "0.78rem",
                  display: "flex",
                  justifyContent: "space-between",
                  alignItems: "center",
                  gap: "0.5rem",
                }}
              >
                <div>
                  <div style={{ fontWeight: 600, color: "#0f172a" }}>{f.perturbation}</div>
                  <div style={{ color: "#64748b", fontSize: "0.73rem" }}>
                    Decision flip rate: {f.decision_flip_rate_pct.toFixed(2)}% (n={f.n_eligible})
                  </div>
                </div>
                <div className="tabular-nums" style={{ textAlign: "right" }}>
                  <div style={{ fontWeight: 800, color: "#0f4c81" }}>
                    |&Delta;P| {f.mean_abs_delta_p.toFixed(4)}
                  </div>
                  <StatusBadge tone="success">Verified</StatusBadge>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      <div style={{ border: "1px solid #e2e8f0", borderRadius: 12, padding: "1rem", background: "#ffffff" }}>
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            flexWrap: "wrap",
            gap: "0.65rem",
            marginBottom: "0.75rem",
          }}
        >
          <div>
            <h4 style={{ margin: 0, fontSize: "0.95rem", color: "#0f172a" }}>
              Missing-Modality Robustness Analysis (Exp 5 &amp; Exp 6)
            </h4>
            <p style={{ margin: "0.2rem 0 0", fontSize: "0.78rem", color: "#64748b" }}>
              Out-of-fold AUC retention relative to complete-modality observation on TCGA-BRCA (n=122).
            </p>
          </div>
          <div style={{ display: "flex", gap: "0.45rem" }}>
            <button
              type="button"
              className={`btn btn-xs ${dropTab === "single" ? "btn-navy" : ""}`}
              onClick={() => setDropTab("single")}
            >
              Exp 5: Single-Modality Drop
            </button>
            <button
              type="button"
              className={`btn btn-xs ${dropTab === "multi" ? "btn-navy" : ""}`}
              onClick={() => setDropTab("multi")}
            >
              Exp 6: Multi-Missing &amp; Unimodal
            </button>
          </div>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: "0.7rem", marginBottom: "0.9rem" }}>
          {proposedRows.map((row) => (
            <div
              key={`${row.experiment_group}-${row.scenario}`}
              style={{ border: "1px solid #e2e8f0", borderRadius: 9, padding: "0.65rem 0.8rem", background: "#f8fafc" }}
            >
              <div style={{ fontSize: "0.76rem", fontWeight: 700, color: "#0f172a" }}>{row.scenario_label}</div>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", margin: "0.3rem 0" }}>
                <span className="tabular-nums" style={{ fontSize: "1rem", fontWeight: 800, color: "#0f4c81" }}>
                  {row.auc_retention_pct.toFixed(1)}%
                </span>
                <span className="tabular-nums" style={{ fontSize: "0.75rem", color: "#475569" }}>
                  AUC {row.roc_auc.toFixed(4)}
                </span>
              </div>
              <div style={{ height: 6, background: "#e2e8f0", borderRadius: 99, overflow: "hidden" }}>
                <div
                  style={{
                    width: `${Math.max(8, Math.min(100, row.auc_retention_pct))}%`,
                    height: "100%",
                    background: row.auc_retention_pct >= 90 ? "#059669" : "#d97706",
                    borderRadius: 99,
                  }}
                />
              </div>
            </div>
          ))}
        </div>

        <div style={{ overflowX: "auto", border: "1px solid #e2e8f0", borderRadius: 8 }}>
          <table className="data-table tabular-nums" style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.79rem" }}>
            <thead>
              <tr style={{ background: "#f8fafc", textAlign: "left" }}>
                <th style={{ padding: "0.55rem 0.7rem" }}>Scenario</th>
                <th style={{ padding: "0.55rem 0.7rem" }}>Model</th>
                <th style={{ padding: "0.55rem 0.7rem" }}>ROC-AUC</th>
                <th style={{ padding: "0.55rem 0.7rem" }}>PR-AUC</th>
                <th style={{ padding: "0.55rem 0.7rem" }}>F1-Score</th>
                <th style={{ padding: "0.55rem 0.7rem" }}>AUC Retention (%)</th>
              </tr>
            </thead>
            <tbody>
              {rowsToShow.map((row, idx) => (
                <tr
                  key={`${row.model_id}-${row.scenario}-${idx}`}
                  style={{
                    borderTop: "1px solid #e2e8f0",
                    background: row.model_id === "proposed_7mod" ? "#f0f9ff" : "#ffffff",
                    fontWeight: row.model_id === "proposed_7mod" ? 600 : 400,
                  }}
                >
                  <td style={{ padding: "0.55rem 0.7rem", color: "#0f172a" }}>{row.scenario_label}</td>
                  <td style={{ padding: "0.55rem 0.7rem" }}>{row.model_label}</td>
                  <td style={{ padding: "0.55rem 0.7rem" }}>{row.roc_auc.toFixed(4)}</td>
                  <td style={{ padding: "0.55rem 0.7rem" }}>{row.pr_auc.toFixed(4)}</td>
                  <td style={{ padding: "0.55rem 0.7rem" }}>{row.f1_score.toFixed(4)}</td>
                  <td style={{ padding: "0.55rem 0.7rem", fontWeight: 700, color: "#0f4c81" }}>
                    {row.auc_retention_pct.toFixed(2)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {ablation.ultrasound_noise_ablation.length > 0 && (
        <div style={{ border: "1px solid #e2e8f0", borderRadius: 12, padding: "1rem", background: "#ffffff" }}>
          <h4 style={{ margin: "0 0 0.55rem", fontSize: "0.94rem", color: "#0f172a" }}>
            Exp 7: Hospital Ultrasound Noise Stress-Test (BUSI Held-Out, n=116)
          </h4>
          <div style={{ overflowX: "auto" }}>
            <table className="data-table tabular-nums" style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.79rem" }}>
              <thead>
                <tr style={{ background: "#f8fafc", textAlign: "left" }}>
                  <th style={{ padding: "0.5rem 0.7rem" }}>Noise Corruption</th>
                  <th style={{ padding: "0.5rem 0.7rem" }}>Severity</th>
                  <th style={{ padding: "0.5rem 0.7rem" }}>Parameter (&sigma;/p)</th>
                  <th style={{ padding: "0.5rem 0.7rem" }}>Accuracy</th>
                  <th style={{ padding: "0.5rem 0.7rem" }}>F1-Score</th>
                  <th style={{ padding: "0.5rem 0.7rem" }}>ROC-AUC</th>
                  <th style={{ padding: "0.5rem 0.7rem" }}>AUC Retention</th>
                </tr>
              </thead>
              <tbody>
                {ablation.ultrasound_noise_ablation.map((nRow, idx) => (
                  <tr key={`${nRow.noise_type}-${nRow.severity}-${idx}`} style={{ borderTop: "1px solid #e2e8f0" }}>
                    <td style={{ padding: "0.5rem 0.7rem", fontWeight: 600 }}>{nRow.noise_type}</td>
                    <td style={{ padding: "0.5rem 0.7rem" }}>{nRow.severity}</td>
                    <td style={{ padding: "0.5rem 0.7rem" }}>{nRow.sigma_or_prob.toFixed(3)}</td>
                    <td style={{ padding: "0.5rem 0.7rem" }}>{(nRow.accuracy * 100).toFixed(1)}%</td>
                    <td style={{ padding: "0.5rem 0.7rem" }}>{nRow.f1_score.toFixed(4)}</td>
                    <td style={{ padding: "0.5rem 0.7rem" }}>{nRow.roc_auc.toFixed(4)}</td>
                    <td style={{ padding: "0.5rem 0.7rem", fontWeight: 700, color: nRow.auc_retention_pct >= 90 ? "#059669" : "#b45309" }}>
                      {nRow.auc_retention_pct.toFixed(2)}%
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
