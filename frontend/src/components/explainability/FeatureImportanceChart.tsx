import { useMemo, useState } from "react";
import type { TabularAttributionBundle } from "../../types";
import { StatusBadge } from "../ui";

export function FeatureImportanceChart({
  bundles,
  mode,
}: {
  bundles: TabularAttributionBundle[];
  mode: "clinician" | "researcher";
}) {
  const [selectedMod, setSelectedMod] = useState<string>("all");

  const flatFeatures = useMemo(() => {
    const items: Array<{
      modalityKey: string;
      modalityLabel: string;
      featureName: string;
      featureValue: number;
      shapValue: number;
      absShap: number;
    }> = [];
    for (const b of bundles) {
      if (selectedMod !== "all" && b.modality_key !== selectedMod) continue;
      for (const f of b.top_features) {
        items.push({
          modalityKey: b.modality_key,
          modalityLabel: b.display_name,
          featureName: f.feature_name,
          featureValue: f.feature_value,
          shapValue: f.shap_value,
          absShap: f.abs_shap_value,
        });
      }
    }
    return items.sort((a, b) => b.absShap - a.absShap).slice(0, 12);
  }, [bundles, selectedMod]);

  if (bundles.length === 0) {
    return (
      <div className="saas-card">
        <h3 style={{ margin: 0, fontSize: "1.06rem", color: "#0f172a" }}>Feature Importance Explorer (SHAP)</h3>
        <p style={{ margin: "0.4rem 0 0", fontSize: "0.82rem", color: "#64748b" }}>
          This case contains only imaging modalities; tabular SHAP biomarker attributions appear when Clinical (WBCD), EHR, or RNA-CNV panels are provided.
        </p>
      </div>
    );
  }

  const positive = flatFeatures.filter((f) => f.shapValue >= 0);
  const negative = flatFeatures.filter((f) => f.shapValue < 0);
  const maxAbs = Math.max(...flatFeatures.map((f) => f.absShap), 1e-4);

  return (
    <div className="saas-card" style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.6rem" }}>
        <div>
          <h3 style={{ margin: 0, fontSize: "1.06rem", color: "#0f172a" }}>
            Feature Importance Explorer (Permutation SHAP)
          </h3>
          <p style={{ margin: "0.2rem 0 0", fontSize: "0.82rem", color: "#64748b" }}>
            {mode === "clinician"
              ? "Factors pushing risk higher versus factors supporting a lower-risk signal."
              : "Exact signed Shapley attribution values computed by coalition permutation around cohort baselines."}
          </p>
        </div>

        <div style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap" }}>
          <button
            type="button"
            className={`btn btn-xs ${selectedMod === "all" ? "btn-navy" : ""}`}
            onClick={() => setSelectedMod("all")}
          >
            All Panels
          </button>
          {bundles.map((b) => (
            <button
              key={b.modality_key}
              type="button"
              className={`btn btn-xs ${selectedMod === b.modality_key ? "btn-navy" : ""}`}
              onClick={() => setSelectedMod(b.modality_key)}
            >
              {b.modality_key}
            </button>
          ))}
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(290px, 1fr))", gap: "1rem" }}>
        <div style={{ border: "1px solid #fecaca", borderRadius: 10, padding: "0.9rem", background: "#fffafa" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.6rem" }}>
            <span style={{ fontWeight: 700, fontSize: "0.85rem", color: "#991b1b" }}>
              Risk-Increasing Drivers ({positive.length})
            </span>
            <StatusBadge tone="danger">+ Risk Shift</StatusBadge>
          </div>
          {positive.length === 0 ? (
            <div style={{ fontSize: "0.79rem", color: "#64748b" }}>No strong positive risk drivers in top slice.</div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem" }}>
              {positive.map((f, idx) => (
                <div key={`${f.featureName}-${idx}`}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.78rem", marginBottom: 2 }}>
                    <span style={{ fontWeight: 600, color: "#0f172a" }}>{f.featureName}</span>
                    <span className="tabular-nums" style={{ fontWeight: 700, color: "#b91c1c" }}>
                      {mode === "researcher"
                        ? `+${f.shapValue.toFixed(4)} (x=${f.featureValue.toFixed(2)})`
                        : `+${((f.absShap / maxAbs) * 100).toFixed(0)}% impact`}
                    </span>
                  </div>
                  <div style={{ height: 7, background: "#fee2e2", borderRadius: 99, overflow: "hidden" }}>
                    <div
                      style={{
                        width: `${Math.max(5, (f.absShap / maxAbs) * 100)}%`,
                        height: "100%",
                        background: "#dc2626",
                        borderRadius: 99,
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        <div style={{ border: "1px solid #bbf7d0", borderRadius: 10, padding: "0.9rem", background: "#f7fff9" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.6rem" }}>
            <span style={{ fontWeight: 700, fontSize: "0.85rem", color: "#166534" }}>
              Protective / Lower-Risk Drivers ({negative.length})
            </span>
            <StatusBadge tone="success">- Risk Shift</StatusBadge>
          </div>
          {negative.length === 0 ? (
            <div style={{ fontSize: "0.79rem", color: "#64748b" }}>No protective negative drivers in top slice.</div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: "0.5rem" }}>
              {negative.map((f, idx) => (
                <div key={`${f.featureName}-${idx}`}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.78rem", marginBottom: 2 }}>
                    <span style={{ fontWeight: 600, color: "#0f172a" }}>{f.featureName}</span>
                    <span className="tabular-nums" style={{ fontWeight: 700, color: "#047857" }}>
                      {mode === "researcher"
                        ? `${f.shapValue.toFixed(4)} (x=${f.featureValue.toFixed(2)})`
                        : `-${((f.absShap / maxAbs) * 100).toFixed(0)}% impact`}
                    </span>
                  </div>
                  <div style={{ height: 7, background: "#dcfce7", borderRadius: 99, overflow: "hidden" }}>
                    <div
                      style={{
                        width: `${Math.max(5, (f.absShap / maxAbs) * 100)}%`,
                        height: "100%",
                        background: "#059669",
                        borderRadius: 99,
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
