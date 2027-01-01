import { useMemo, useState } from "react";
import type { ConfusionMatrixMetrics, ModelCurveBundle } from "../../types";
import { StatusBadge } from "../ui";

export function ConfusionMatrix({
  curveModels,
  defaultModelId = "proposed_7mod_calibrated",
}: {
  curveModels: ModelCurveBundle[];
  defaultModelId?: string;
}) {
  const [selectedModelId, setSelectedModelId] = useState(defaultModelId);
  const [thresholdIdx, setThresholdIdx] = useState<number>(4); // 0.50 default

  const selectedModel = useMemo(
    () => curveModels.find((m) => m.model_id === selectedModelId) ?? curveModels[0],
    [curveModels, selectedModelId]
  );

  const matrices = selectedModel?.confusion_matrices ?? [];
  const activeCm: ConfusionMatrixMetrics | undefined = useMemo(() => {
    if (matrices.length === 0) return undefined;
    const bounded = Math.max(0, Math.min(matrices.length - 1, thresholdIdx));
    return matrices[bounded];
  }, [matrices, thresholdIdx]);

  if (!selectedModel || !activeCm) {
    return null;
  }

  const total = Math.max(activeCm.tp + activeCm.fp + activeCm.tn + activeCm.fn, 1);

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
        <label style={{ display: "inline-flex", alignItems: "center", gap: "0.5rem", fontSize: "0.82rem", fontWeight: 600, color: "#334155" }}>
          <span>Model:</span>
          <select
            className="input-field"
            style={{ width: "auto", minWidth: 250, padding: "0.35rem 0.65rem" }}
            value={selectedModel.model_id}
            onChange={(e) => {
              setSelectedModelId(e.target.value);
              const idx50 = curveModels
                .find((m) => m.model_id === e.target.value)
                ?.confusion_matrices.findIndex((c) => Math.abs(c.threshold - 0.5) < 0.01);
              setThresholdIdx(idx50 !== undefined && idx50 >= 0 ? idx50 : 0);
            }}
            aria-label="Select model for confusion matrix"
          >
            {curveModels.map((m) => (
              <option key={m.model_id} value={m.model_id}>
                {m.display_name} ({m.cohort})
              </option>
            ))}
          </select>
        </label>

        <div style={{ display: "flex", alignItems: "center", gap: "0.65rem", flexWrap: "wrap" }}>
          <label
            htmlFor="cm-threshold-slider"
            style={{ fontSize: "0.82rem", fontWeight: 600, color: "#334155" }}
          >
            Decision Threshold:
          </label>
          <input
            id="cm-threshold-slider"
            type="range"
            min={0}
            max={Math.max(matrices.length - 1, 0)}
            step={1}
            value={Math.min(thresholdIdx, Math.max(matrices.length - 1, 0))}
            onChange={(e) => setThresholdIdx(Number(e.target.value))}
            style={{ width: 150 }}
          />
          <StatusBadge tone="info">p &ge; {activeCm.threshold.toFixed(2)}</StatusBadge>
        </div>
      </div>

      <div
        style={{
          display: "grid",
          gridTemplateColumns: "repeat(auto-fit, minmax(290px, 1fr))",
          gap: "1rem",
          alignItems: "stretch",
        }}
      >
        <div
          style={{
            border: "1px solid #e2e8f0",
            borderRadius: 12,
            padding: "1rem",
            background: "#ffffff",
          }}
        >
          <div style={{ display: "grid", gridTemplateColumns: "92px 1fr 1fr", gap: "0.55rem", alignItems: "center" }}>
            <div />
            <div style={{ textAlign: "center", fontSize: "0.75rem", fontWeight: 700, color: "#475569" }}>
              Pred: Negative (0)
            </div>
            <div style={{ textAlign: "center", fontSize: "0.75rem", fontWeight: 700, color: "#475569" }}>
              Pred: Positive (1)
            </div>

            <div style={{ fontSize: "0.75rem", fontWeight: 700, color: "#475569", textAlign: "right", paddingRight: "0.3rem" }}>
              Actual: Neg (0)
            </div>
            <div
              style={{
                borderRadius: 10,
                padding: "0.9rem 0.6rem",
                textAlign: "center",
                background: "#ecfdf5",
                border: "1px solid #a7f3d0",
              }}
            >
              <div style={{ fontSize: "0.7rem", fontWeight: 700, color: "#047857" }}>True Negative (TN)</div>
              <div className="tabular-nums" style={{ fontSize: "1.45rem", fontWeight: 800, color: "#065f46" }}>
                {activeCm.tn}
              </div>
              <div style={{ fontSize: "0.72rem", color: "#047857" }}>{((activeCm.tn / total) * 100).toFixed(1)}%</div>
            </div>
            <div
              style={{
                borderRadius: 10,
                padding: "0.9rem 0.6rem",
                textAlign: "center",
                background: "#fffbeb",
                border: "1px solid #fde68a",
              }}
            >
              <div style={{ fontSize: "0.7rem", fontWeight: 700, color: "#b45309" }}>False Positive (FP)</div>
              <div className="tabular-nums" style={{ fontSize: "1.45rem", fontWeight: 800, color: "#92400e" }}>
                {activeCm.fp}
              </div>
              <div style={{ fontSize: "0.72rem", color: "#b45309" }}>{((activeCm.fp / total) * 100).toFixed(1)}%</div>
            </div>

            <div style={{ fontSize: "0.75rem", fontWeight: 700, color: "#475569", textAlign: "right", paddingRight: "0.3rem" }}>
              Actual: Pos (1)
            </div>
            <div
              style={{
                borderRadius: 10,
                padding: "0.9rem 0.6rem",
                textAlign: "center",
                background: "#fef2f2",
                border: "1px solid #fecaca",
              }}
            >
              <div style={{ fontSize: "0.7rem", fontWeight: 700, color: "#b91c1c" }}>False Negative (FN)</div>
              <div className="tabular-nums" style={{ fontSize: "1.45rem", fontWeight: 800, color: "#991b1b" }}>
                {activeCm.fn}
              </div>
              <div style={{ fontSize: "0.72rem", color: "#b91c1c" }}>{((activeCm.fn / total) * 100).toFixed(1)}%</div>
            </div>
            <div
              style={{
                borderRadius: 10,
                padding: "0.9rem 0.6rem",
                textAlign: "center",
                background: "#eff6ff",
                border: "1px solid #bfdbfe",
              }}
            >
              <div style={{ fontSize: "0.7rem", fontWeight: 700, color: "#1d4ed8" }}>True Positive (TP)</div>
              <div className="tabular-nums" style={{ fontSize: "1.45rem", fontWeight: 800, color: "#1e3a8a" }}>
                {activeCm.tp}
              </div>
              <div style={{ fontSize: "0.72rem", color: "#1d4ed8" }}>{((activeCm.tp / total) * 100).toFixed(1)}%</div>
            </div>
          </div>
        </div>

        <div
          style={{
            border: "1px solid #e2e8f0",
            borderRadius: 12,
            padding: "1rem",
            background: "#f8fafc",
            display: "flex",
            flexDirection: "column",
            justifyContent: "space-between",
            gap: "0.75rem",
          }}
        >
          <div>
            <h4 style={{ margin: "0 0 0.55rem", fontSize: "0.92rem", color: "#0f172a" }}>
              Operating Metrics ({selectedModel.evaluation_protocol})
            </h4>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(2, minmax(110px, 1fr))", gap: "0.6rem" }}>
              <div>
                <div style={{ fontSize: "0.72rem", color: "#64748b" }}>Accuracy</div>
                <div className="tabular-nums" style={{ fontSize: "1.05rem", fontWeight: 700, color: "#0f172a" }}>
                  {(activeCm.accuracy * 100).toFixed(1)}%
                </div>
              </div>
              <div>
                <div style={{ fontSize: "0.72rem", color: "#64748b" }}>F1-Score</div>
                <div className="tabular-nums" style={{ fontSize: "1.05rem", fontWeight: 700, color: "#0f172a" }}>
                  {activeCm.f1_score.toFixed(4)}
                </div>
              </div>
              <div>
                <div style={{ fontSize: "0.72rem", color: "#64748b" }}>Sensitivity (Recall)</div>
                <div className="tabular-nums" style={{ fontSize: "1.05rem", fontWeight: 700, color: "#047857" }}>
                  {(activeCm.recall_sensitivity * 100).toFixed(1)}%
                </div>
              </div>
              <div>
                <div style={{ fontSize: "0.72rem", color: "#64748b" }}>Specificity</div>
                <div className="tabular-nums" style={{ fontSize: "1.05rem", fontWeight: 700, color: "#0f4c81" }}>
                  {(activeCm.specificity * 100).toFixed(1)}%
                </div>
              </div>
              <div>
                <div style={{ fontSize: "0.72rem", color: "#64748b" }}>Precision (PPV)</div>
                <div className="tabular-nums" style={{ fontSize: "1.05rem", fontWeight: 700, color: "#0f172a" }}>
                  {(activeCm.precision * 100).toFixed(1)}%
                </div>
              </div>
              <div>
                <div style={{ fontSize: "0.72rem", color: "#64748b" }}>Evaluated Cases</div>
                <div className="tabular-nums" style={{ fontSize: "1.05rem", fontWeight: 700, color: "#0f172a" }}>
                  n = {selectedModel.n_samples}
                </div>
              </div>
            </div>
          </div>

          <p style={{ margin: 0, fontSize: "0.79rem", color: "#475569", lineHeight: 1.45 }}>
            Clinical Tradeoff: Adjusting threshold from 0.30 to 0.70 prioritizes fewer missed positive findings (lower FN at low threshold) versus higher precision / fewer false escalations (lower FP at high threshold).
          </p>
        </div>
      </div>
    </div>
  );
}
