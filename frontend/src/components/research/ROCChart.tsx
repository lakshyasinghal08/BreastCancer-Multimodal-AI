import { useMemo, useState } from "react";
import type { CurvePoint, ModelCurveBundle } from "../../types";
import { InfoTooltip, StatusBadge } from "../ui";

const SERIES_COLORS = ["#0f4c81", "#059669", "#d97706", "#7c3aed", "#dc2626"];

function SvgCurvePanel({
  title,
  xLabel,
  yLabel,
  diagonalBaseline,
  series,
}: {
  title: string;
  xLabel: string;
  yLabel: string;
  diagonalBaseline: boolean;
  series: Array<{
    id: string;
    label: string;
    scoreLabel: string;
    color: string;
    points: CurvePoint[];
  }>;
}) {
  const [hoverInfo, setHoverInfo] = useState<{
    seriesLabel: string;
    x: number;
    y: number;
    threshold?: number | null;
  } | null>(null);

  const w = 440;
  const h = 300;
  const pad = { top: 18, right: 20, bottom: 42, left: 48 };
  const plotW = w - pad.left - pad.right;
  const plotH = h - pad.top - pad.bottom;

  const toX = (v: number) => pad.left + Math.max(0, Math.min(1, v)) * plotW;
  const toY = (v: number) => pad.top + (1 - Math.max(0, Math.min(1, v))) * plotH;

  return (
    <div
      style={{
        border: "1px solid #e2e8f0",
        borderRadius: 12,
        background: "#ffffff",
        padding: "0.95rem 1rem",
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.5rem", marginBottom: "0.5rem" }}>
        <h4 style={{ margin: 0, fontSize: "0.94rem", color: "#0f172a" }}>{title}</h4>
        {hoverInfo ? (
          <span className="tabular-nums" style={{ fontSize: "0.75rem", fontWeight: 600, color: "#0f4c81" }}>
            {hoverInfo.seriesLabel}: ({hoverInfo.x.toFixed(3)}, {hoverInfo.y.toFixed(3)})
            {hoverInfo.threshold != null ? ` @ t=${hoverInfo.threshold.toFixed(2)}` : ""}
          </span>
        ) : (
          <span style={{ fontSize: "0.74rem", color: "#64748b" }}>Hover curve points to inspect exact threshold</span>
        )}
      </div>

      <svg
        viewBox={`0 0 ${w} ${h}`}
        style={{ width: "100%", height: "auto", display: "block" }}
        role="img"
        aria-label={title}
      >
        {[0, 0.25, 0.5, 0.75, 1.0].map((tick) => {
          const xPos = toX(tick);
          const yPos = toY(tick);
          return (
            <g key={tick}>
              <line x1={pad.left} y1={yPos} x2={w - pad.right} y2={yPos} stroke="#f1f5f9" strokeWidth={1} />
              <line x1={xPos} y1={pad.top} x2={xPos} y2={h - pad.bottom} stroke="#f1f5f9" strokeWidth={1} />
              <text x={pad.left - 8} y={yPos + 4} textAnchor="end" fontSize="10" fill="#64748b">
                {tick.toFixed(2)}
              </text>
              <text x={xPos} y={h - pad.bottom + 15} textAnchor="middle" fontSize="10" fill="#64748b">
                {tick.toFixed(2)}
              </text>
            </g>
          );
        })}

        <line x1={pad.left} y1={pad.top} x2={pad.left} y2={h - pad.bottom} stroke="#94a3b8" strokeWidth={1.2} />
        <line x1={pad.left} y1={h - pad.bottom} x2={w - pad.right} y2={h - pad.bottom} stroke="#94a3b8" strokeWidth={1.2} />

        {diagonalBaseline && (
          <line
            x1={toX(0)}
            y1={toY(0)}
            x2={toX(1)}
            y2={toY(1)}
            stroke="#94a3b8"
            strokeDasharray="5 4"
            strokeWidth={1.3}
          />
        )}

        {series.map((s) => {
          if (s.points.length < 2) return null;
          const d = s.points
            .map((p, idx) => `${idx === 0 ? "M" : "L"} ${toX(p.x).toFixed(1)} ${toY(p.y).toFixed(1)}`)
            .join(" ");
          return (
            <g key={s.id}>
              <path d={d} fill="none" stroke={s.color} strokeWidth={2.3} strokeLinecap="round" strokeLinejoin="round" />
              {s.points
                .filter((_, idx) => idx % Math.max(1, Math.floor(s.points.length / 18)) === 0 || idx === s.points.length - 1)
                .map((p, idx) => (
                  <circle
                    key={`${s.id}-${idx}`}
                    cx={toX(p.x)}
                    cy={toY(p.y)}
                    r={4}
                    fill={s.color}
                    fillOpacity={0.22}
                    stroke={s.color}
                    strokeWidth={1}
                    style={{ cursor: "pointer" }}
                    onMouseEnter={() =>
                      setHoverInfo({
                        seriesLabel: s.label,
                        x: p.x,
                        y: p.y,
                        threshold: p.threshold,
                      })
                    }
                    onMouseLeave={() => setHoverInfo(null)}
                  />
                ))}
            </g>
          );
        })}

        <text x={pad.left + plotW / 2} y={h - 6} textAnchor="middle" fontSize="11" fontWeight="600" fill="#334155">
          {xLabel}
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
          {yLabel}
        </text>
      </svg>

      <div style={{ display: "flex", flexWrap: "wrap", gap: "0.65rem", marginTop: "0.55rem" }}>
        {series.map((s) => (
          <div key={s.id} style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem", fontSize: "0.75rem", color: "#334155" }}>
            <span style={{ width: 11, height: 11, borderRadius: 3, background: s.color, display: "inline-block" }} />
            <span style={{ fontWeight: 600 }}>{s.label}</span>
            <span className="tabular-nums" style={{ color: "#64748b" }}>
              ({s.scoreLabel})
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

export function ROCChart({ curveModels }: { curveModels: ModelCurveBundle[] }) {
  const [cohortGroup, setCohortGroup] = useState<"multimodal" | "unimodal">("multimodal");
  const [primaryId, setPrimaryId] = useState<string>("proposed_7mod_calibrated");

  const filteredModels = useMemo(() => {
    const mm = curveModels.filter((m) => m.track.includes("Multimodal"));
    const uni = curveModels.filter((m) => !m.track.includes("Multimodal"));
    return cohortGroup === "multimodal" ? mm : uni;
  }, [curveModels, cohortGroup]);

  const activeSelection = useMemo(() => {
    const chosen = filteredModels.find((m) => m.model_id === primaryId) ?? filteredModels[0];
    if (!chosen) return [];
    if (cohortGroup === "multimodal") {
      // Compare selected multimodal model alongside other TCGA multimodal baselines on identical patient split
      const ordered = [
        chosen,
        ...filteredModels.filter((m) => m.model_id !== chosen.model_id && m.model_id !== "proposed_7mod_raw"),
      ];
      return ordered.slice(0, 4);
    }
    return [chosen];
  }, [filteredModels, primaryId, cohortGroup]);

  const rocSeries = activeSelection.map((m, idx) => ({
    id: m.model_id,
    label: m.display_name,
    scoreLabel: `AUC ${m.roc_auc.toFixed(4)} | n=${m.n_samples}`,
    color: SERIES_COLORS[idx % SERIES_COLORS.length],
    points: m.roc_points,
  }));

  const prSeries = activeSelection.map((m, idx) => ({
    id: m.model_id,
    label: m.display_name,
    scoreLabel: `AP ${m.average_precision.toFixed(4)} | n=${m.n_samples}`,
    color: SERIES_COLORS[idx % SERIES_COLORS.length],
    points: m.pr_points,
  }));

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "0.75rem",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: "0.55rem", flexWrap: "wrap" }}>
          <button
            type="button"
            className={`btn btn-xs ${cohortGroup === "multimodal" ? "btn-navy" : ""}`}
            onClick={() => {
              setCohortGroup("multimodal");
              setPrimaryId("proposed_7mod_calibrated");
            }}
          >
            TCGA Multimodal Models (n=122 OOF)
          </button>
          <button
            type="button"
            className={`btn btn-xs ${cohortGroup === "unimodal" ? "btn-navy" : ""}`}
            onClick={() => {
              setCohortGroup("unimodal");
              const firstUni = curveModels.find((m) => !m.track.includes("Multimodal"));
              if (firstUni) setPrimaryId(firstUni.model_id);
            }}
          >
            Unimodal Experts (Held-Out / OOF)
          </button>
          <InfoTooltip
            text="All curves are computed directly from saved out-of-fold or held-out test prediction parquet files under outputs/final_experiments/."
            label="About ROC and PR curves"
          />
        </div>

        <label style={{ display: "inline-flex", alignItems: "center", gap: "0.5rem", fontSize: "0.82rem", fontWeight: 600, color: "#334155" }}>
          <span>Focus Model:</span>
          <select
            className="input-field"
            style={{ width: "auto", minWidth: 230, padding: "0.35rem 0.65rem" }}
            value={activeSelection[0]?.model_id ?? ""}
            onChange={(e) => setPrimaryId(e.target.value)}
            aria-label="Select model for ROC and PR curves"
          >
            {filteredModels.map((m) => (
              <option key={m.model_id} value={m.model_id}>
                {m.display_name} (AUC {m.roc_auc.toFixed(4)})
              </option>
            ))}
          </select>
        </label>
      </div>

      {cohortGroup === "multimodal" && (
        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
          <StatusBadge tone="info">Multi-Model Overlay</StatusBadge>
          <span style={{ fontSize: "0.8rem", color: "#475569" }}>
            Plotting all TCGA 5-fold patient-disjoint OOF architectures simultaneously on identical labels (n=122: 72 T2+, 50 T1).
          </span>
        </div>
      )}

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))",
          gap: "1rem",
        }}
      >
        <SvgCurvePanel
          title="Receiver Operating Characteristic (ROC Curve)"
          xLabel="False Positive Rate (1 - Specificity)"
          yLabel="True Positive Rate (Sensitivity)"
          diagonalBaseline
          series={rocSeries}
        />
        <SvgCurvePanel
          title="Precision-Recall (PR Curve)"
          xLabel="Recall (Sensitivity)"
          yLabel="Precision (Positive Predictive Value)"
          diagonalBaseline={false}
          series={prSeries}
        />
      </div>
    </div>
  );
}
