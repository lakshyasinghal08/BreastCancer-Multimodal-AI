import { useState } from "react";
import type {
  CalibrationBin,
  CalibrationSummaryRow,
  ConfidenceHistogramBin,
  TriageTierRow,
  UncertaintyHistogramBin,
} from "../../types";
import { StatusBadge } from "../ui";

export function CalibrationChart({
  summary,
  rawBins,
  calibratedBins,
  confidenceHistogram,
  triageTiers,
  uncertaintyHistogram,
}: {
  summary: CalibrationSummaryRow[];
  rawBins: CalibrationBin[];
  calibratedBins: CalibrationBin[];
  confidenceHistogram: ConfidenceHistogramBin[];
  triageTiers: TriageTierRow[];
  uncertaintyHistogram: UncertaintyHistogramBin[];
}) {
  const [hoverBin, setHoverBin] = useState<string | null>(null);

  const w = 440;
  const h = 290;
  const pad = { top: 18, right: 20, bottom: 42, left: 48 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  const toX = (v: number) => pad.left + Math.max(0, Math.min(1, v)) * plotW;
  const toY = (v: number) => pad.top + (1 - Math.max(0, Math.min(1, v))) * plotH;

  const rawPoints = rawBins.filter((b) => b.mean_predicted_prob != null && b.empirical_positive_rate != null);
  const calPoints = calibratedBins.filter((b) => b.mean_predicted_prob != null && b.empirical_positive_rate != null);

  const rawPath = rawPoints
    .map(
      (b, idx) =>
        `${idx === 0 ? "M" : "L"} ${toX(b.mean_predicted_prob ?? 0).toFixed(1)} ${toY(b.empirical_positive_rate ?? 0).toFixed(1)}`
    )
    .join(" ");

  const calPath = calPoints
    .map(
      (b, idx) =>
        `${idx === 0 ? "M" : "L"} ${toX(b.mean_predicted_prob ?? 0).toFixed(1)} ${toY(b.empirical_positive_rate ?? 0).toFixed(1)}`
    )
    .join(" ");

  const maxConfCount = Math.max(
    ...confidenceHistogram.map((c) => Math.max(c.raw_count, c.calibrated_count)),
    1
  );
  const maxUncCount = Math.max(...uncertaintyHistogram.map((u) => u.count), 1);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.15rem" }}>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(310px, 1fr))", gap: "1rem" }}>
        <div style={{ border: "1px solid #e2e8f0", borderRadius: 12, padding: "1rem", background: "#ffffff" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.45rem" }}>
            <h4 style={{ margin: 0, fontSize: "0.93rem", color: "#0f172a" }}>
              Reliability Diagram (Calibration Curve)
            </h4>
            <span style={{ fontSize: "0.74rem", color: "#64748b" }}>
              {hoverBin ?? "Dashed line = Ideal perfect calibration"}
            </span>
          </div>
          <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: "auto", display: "block" }}>
            {[0, 0.25, 0.5, 0.75, 1].map((t) => (
              <g key={t}>
                <line x1={pad.left} y1={toY(t)} x2={w - pad.right} y2={toY(t)} stroke="#f1f5f9" />
                <line x1={toX(t)} y1={pad.top} x2={toX(t)} y2={h - pad.bottom} stroke="#f1f5f9" />
                <text x={pad.left - 8} y={toY(t) + 4} textAnchor="end" fontSize="10" fill="#64748b">
                  {t.toFixed(2)}
                </text>
                <text x={toX(t)} y={h - pad.bottom + 15} textAnchor="middle" fontSize="10" fill="#64748b">
                  {t.toFixed(2)}
                </text>
              </g>
            ))}
            <line x1={toX(0)} y1={toY(0)} x2={toX(1)} y2={toY(1)} stroke="#94a3b8" strokeDasharray="5 4" strokeWidth={1.3} />
            {rawPath && <path d={rawPath} fill="none" stroke="#d97706" strokeWidth={2} strokeDasharray="4 3" />}
            {calPath && <path d={calPath} fill="none" stroke="#0f4c81" strokeWidth={2.5} />}

            {calPoints.map((b) => (
              <circle
                key={`cal-${b.bin_label}`}
                cx={toX(b.mean_predicted_prob ?? 0)}
                cy={toY(b.empirical_positive_rate ?? 0)}
                r={5}
                fill="#0f4c81"
                style={{ cursor: "pointer" }}
                onMouseEnter={() =>
                  setHoverBin(
                    `Calibrated [${b.bin_label}]: pred=${(b.mean_predicted_prob ?? 0).toFixed(2)}, actual=${(b.empirical_positive_rate ?? 0).toFixed(2)} (n=${b.count})`
                  )
                }
                onMouseLeave={() => setHoverBin(null)}
              />
            ))}
            <text x={pad.left + plotW / 2} y={h - 6} textAnchor="middle" fontSize="11" fontWeight="600" fill="#334155">
              Mean Predicted Probability
            </text>
            <text
              x={14}
              y={pad.top + plotH / 2}
              textAnchor="middle"
              fontSize="11"
              fontWeight="600"
              fill="#334155"
              transform={`rotate(-90, 14, ${pad.top + plotH / 2})`}
            >
              Observed Fraction Positive
            </text>
          </svg>
          <div style={{ display: "flex", gap: "1rem", fontSize: "0.75rem", color: "#334155", marginTop: "0.4rem" }}>
            <span style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
              <span style={{ width: 12, height: 3, background: "#d97706", display: "inline-block" }} />
              Uncalibrated Raw
            </span>
            <span style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
              <span style={{ width: 12, height: 3, background: "#0f4c81", display: "inline-block" }} />
              Temperature Scaled (Val-Fit)
            </span>
          </div>
        </div>

        <div style={{ border: "1px solid #e2e8f0", borderRadius: 12, padding: "1rem", background: "#ffffff" }}>
          <h4 style={{ margin: "0 0 0.55rem", fontSize: "0.93rem", color: "#0f172a" }}>
            Confidence Histogram &amp; Calibration Metrics
          </h4>
          <p style={{ margin: "0 0 0.65rem", fontSize: "0.78rem", color: "#64748b" }}>
            Temperature scaling removes extreme overconfident 0.0 / 1.0 spikes and aligns probabilities with real clinical risk.
          </p>
          <div style={{ display: "flex", flexDirection: "column", gap: "0.35rem", marginBottom: "0.85rem" }}>
            {confidenceHistogram.map((bin) => (
              <div key={bin.bin_label} style={{ display: "grid", gridTemplateColumns: "62px 1fr 48px", gap: "0.5rem", alignItems: "center", fontSize: "0.73rem" }}>
                <span className="tabular-nums" style={{ color: "#475569" }}>{bin.bin_label}</span>
                <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                  <div style={{ height: 5, background: "#fef3c7", borderRadius: 99 }}>
                    <div style={{ width: `${(bin.raw_count / maxConfCount) * 100}%`, height: "100%", background: "#d97706", borderRadius: 99 }} />
                  </div>
                  <div style={{ height: 5, background: "#dbeafe", borderRadius: 99 }}>
                    <div style={{ width: `${(bin.calibrated_count / maxConfCount) * 100}%`, height: "100%", background: "#0f4c81", borderRadius: 99 }} />
                  </div>
                </div>
                <span className="tabular-nums" style={{ color: "#0f172a", textAlign: "right" }}>
                  {bin.calibrated_count}/{bin.raw_count}
                </span>
              </div>
            ))}
          </div>

          <div style={{ overflowX: "auto" }}>
            <table className="data-table tabular-nums" style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.76rem" }}>
              <thead>
                <tr style={{ background: "#f8fafc", textAlign: "left" }}>
                  <th style={{ padding: "0.45rem 0.55rem" }}>State</th>
                  <th style={{ padding: "0.45rem 0.55rem" }}>ECE</th>
                  <th style={{ padding: "0.45rem 0.55rem" }}>Brier</th>
                  <th style={{ padding: "0.45rem 0.55rem" }}>NLL</th>
                  <th style={{ padding: "0.45rem 0.55rem" }}>MC Std</th>
                </tr>
              </thead>
              <tbody>
                {summary.map((s) => (
                  <tr key={s.state} style={{ borderTop: "1px solid #e2e8f0" }}>
                    <td style={{ padding: "0.45rem 0.55rem", fontWeight: 600 }}>{s.state}</td>
                    <td style={{ padding: "0.45rem 0.55rem" }}>{s.ece.toFixed(4)}</td>
                    <td style={{ padding: "0.45rem 0.55rem" }}>{s.brier_score.toFixed(4)}</td>
                    <td style={{ padding: "0.45rem 0.55rem" }}>{s.nll.toFixed(4)}</td>
                    <td style={{ padding: "0.45rem 0.55rem" }}>{s.mean_mc_std.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))", gap: "1rem" }}>
        <div style={{ border: "1px solid #e2e8f0", borderRadius: 12, padding: "1rem", background: "#ffffff" }}>
          <h4 style={{ margin: "0 0 0.55rem", fontSize: "0.93rem", color: "#0f172a" }}>
            Uncertainty Quantification (20-Pass MC Dropout Std)
          </h4>
          <p style={{ margin: "0 0 0.65rem", fontSize: "0.78rem", color: "#64748b" }}>
            Distribution of epistemic uncertainty (&sigma;) across all 122 TCGA OOF patients, stacked by prediction correctness.
          </p>
          <div style={{ display: "flex", flexDirection: "column", gap: "0.45rem" }}>
            {uncertaintyHistogram.map((u) => (
              <div key={u.bin_label} style={{ display: "grid", gridTemplateColumns: "94px 1fr 56px", gap: "0.5rem", alignItems: "center", fontSize: "0.75rem" }}>
                <span className="tabular-nums" style={{ color: "#475569" }}>&sigma; {u.bin_label}</span>
                <div style={{ height: 11, background: "#f1f5f9", borderRadius: 99, display: "flex", overflow: "hidden" }}>
                  <div
                    style={{ width: `${(u.correct_count / maxUncCount) * 100}%`, background: "#059669" }}
                    title={`Correct: ${u.correct_count}`}
                  />
                  <div
                    style={{ width: `${(u.incorrect_count / maxUncCount) * 100}%`, background: "#dc2626" }}
                    title={`Incorrect: ${u.incorrect_count}`}
                  />
                </div>
                <span className="tabular-nums" style={{ textAlign: "right", fontWeight: 600 }}>
                  {u.count} ({u.correct_count}✓)
                </span>
              </div>
            ))}
          </div>
        </div>

        <div style={{ border: "1px solid #e2e8f0", borderRadius: 12, padding: "1rem", background: "#ffffff" }}>
          <h4 style={{ margin: "0 0 0.55rem", fontSize: "0.93rem", color: "#0f172a" }}>
            3-Tier Clinical Safety Triage Distribution
          </h4>
          <div style={{ display: "flex", flexDirection: "column", gap: "0.6rem" }}>
            {triageTiers.map((tier) => {
              const tone = tier.triage_tier.includes("Tier1")
                ? "success"
                : tier.triage_tier.includes("Tier2")
                  ? "info"
                  : "warning";
              return (
                <div
                  key={tier.triage_tier}
                  style={{ border: "1px solid #e2e8f0", borderRadius: 9, padding: "0.65rem 0.8rem", background: "#f8fafc" }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.4rem" }}>
                    <span style={{ fontWeight: 700, fontSize: "0.82rem", color: "#0f172a" }}>{tier.triage_tier}</span>
                    <StatusBadge tone={tone}>
                      {tier.patient_count} patients ({tier.pct_of_cohort.toFixed(1)}%)
                    </StatusBadge>
                  </div>
                  <div className="tabular-nums" style={{ fontSize: "0.75rem", color: "#475569", marginTop: "0.25rem" }}>
                    Accuracy: {(tier.calibrated_accuracy * 100).toFixed(1)}% &bull; Mean MC Std: {tier.mean_mc_std.toFixed(4)} &bull; Mean Entropy: {tier.mean_entropy.toFixed(4)}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}
