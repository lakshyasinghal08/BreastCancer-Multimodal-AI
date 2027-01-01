import { useEffect, useMemo, useState } from "react";
import type {
  CounterfactualScenarioState,
  ModalityBreakdownItem,
  SimulationResponse,
  TabularAttributionBundle,
} from "../../types";
import { InfoTooltip, StatusBadge } from "../ui";

export function WhatIfSimulator({
  baseline,
  breakdown,
  featureDrivers,
  mode,
  simResult,
  simulating,
  simError,
  onRunSimulation,
  onResetSimulation,
}: {
  baseline: CounterfactualScenarioState;
  breakdown: ModalityBreakdownItem[];
  featureDrivers: TabularAttributionBundle[];
  mode: "clinician" | "researcher";
  simResult: SimulationResponse | null;
  simulating: boolean;
  simError: string | null;
  onRunSimulation: (removedModalities: string[], modifiedFeatures: Record<string, number>) => void;
  onResetSimulation: () => void;
}) {
  const activeModalities = useMemo(
    () => breakdown.filter((b) => b.present),
    [breakdown]
  );

  const [removedModalities, setRemovedModalities] = useState<string[]>([]);
  const [featureEdits, setFeatureEdits] = useState<Record<string, number>>({});

  // Build baseline feature map from SHAP bundles (up to 6 top numeric drivers)
  const adjustableFeatures = useMemo(() => {
    const items: Array<{ key: string; label: string; modalityKey: string; baseVal: number }> = [];
    for (const bundle of featureDrivers) {
      for (const f of bundle.top_features.slice(0, 3)) {
        const key = `${bundle.modality_key}.${f.feature_name}`;
        items.push({
          key,
          label: `${f.feature_name} (${bundle.modality_key})`,
          modalityKey: bundle.modality_key,
          baseVal: f.feature_value,
        });
      }
    }
    return items.slice(0, 6);
  }, [featureDrivers]);

  useEffect(() => {
    setRemovedModalities([]);
    const initial: Record<string, number> = {};
    for (const f of adjustableFeatures) {
      initial[f.key] = f.baseVal;
    }
    setFeatureEdits(initial);
  }, [adjustableFeatures]);

  const toggleModalityRemoval = (modKey: string) => {
    setRemovedModalities((prev) => {
      if (prev.includes(modKey)) {
        return prev.filter((k) => k !== modKey);
      }
      // Guarantee at least 1 active modality stays active
      if (activeModalities.length - prev.length <= 1) {
        return prev;
      }
      return [...prev, modKey];
    });
  };

  const dirtyFeaturePayload = useMemo(() => {
    const mods: Record<string, number> = {};
    for (const f of adjustableFeatures) {
      if (removedModalities.includes(f.modalityKey)) continue;
      const cur = featureEdits[f.key];
      if (cur !== undefined && Math.abs(cur - f.baseVal) > 1e-4) {
        mods[f.key] = Number(cur.toFixed(4));
      }
    }
    return mods;
  }, [adjustableFeatures, featureEdits, removedModalities]);

  const canRun = !simulating && activeModalities.length - removedModalities.length >= 1;

  return (
    <div className="saas-card" style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "0.75rem", flexWrap: "wrap" }}>
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: "0.45rem", flexWrap: "wrap" }}>
            <h3 style={{ margin: 0, fontSize: "1.06rem", color: "#0f172a" }}>
              Interactive What-If Simulation Panel
            </h3>
            <StatusBadge tone="info">Live PyTorch Re-Evaluation</StatusBadge>
            <InfoTooltip
              text="Re-executes the real frozen Unified7ModalityFusionNet, TemperatureScaler, and MC Dropout checks after masking modalities or shifting biomarkers."
              label="About What-If Simulator"
            />
          </div>
          <p style={{ margin: "0.25rem 0 0", fontSize: "0.82rem", color: "#64748b" }}>
            Toggle available exams off or adjust biomarker measurements to observe Before vs After predictions live.
          </p>
        </div>

        <div style={{ display: "flex", gap: "0.45rem" }}>
          <button
            type="button"
            className="btn btn-xs"
            disabled={simulating}
            onClick={() => {
              setRemovedModalities([]);
              const resetMap: Record<string, number> = {};
              for (const f of adjustableFeatures) resetMap[f.key] = f.baseVal;
              setFeatureEdits(resetMap);
              onResetSimulation();
            }}
          >
            Reset Inputs
          </button>
          <button
            type="button"
            className="btn btn-navy btn-xs"
            disabled={!canRun}
            onClick={() => onRunSimulation(removedModalities, dirtyFeaturePayload)}
          >
            {simulating ? "Simulating..." : "Run What-If Simulation"}
          </button>
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))", gap: "1rem" }}>
        <div style={{ border: "1px solid #e2e8f0", borderRadius: 10, padding: "0.9rem", background: "#f8fafc" }}>
          <div style={{ fontSize: "0.8rem", fontWeight: 700, color: "#0f172a", marginBottom: "0.45rem" }}>
            1. Simulate Missing Modalities ({activeModalities.length - removedModalities.length}/{activeModalities.length} Retained)
          </div>
          <p style={{ margin: "0 0 0.6rem", fontSize: "0.75rem", color: "#64748b" }}>
            Click an active modality to mask it out (`w_k = 0.00`). At least one modality must stay active.
          </p>
          <div style={{ display: "flex", flexDirection: "column", gap: "0.45rem" }}>
            {activeModalities.map((m) => {
              const isRemoved = removedModalities.includes(m.modality_key);
              const lastRemaining = !isRemoved && activeModalities.length - removedModalities.length <= 1;
              return (
                <label
                  key={m.modality_key}
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: "0.5rem",
                    padding: "0.5rem 0.7rem",
                    borderRadius: 8,
                    border: `1px solid ${isRemoved ? "#fecaca" : "#cbd5e1"}`,
                    background: isRemoved ? "#fef2f2" : "#ffffff",
                    cursor: lastRemaining ? "not-allowed" : "pointer",
                    fontSize: "0.81rem",
                  }}
                >
                  <span style={{ display: "inline-flex", alignItems: "center", gap: "0.5rem" }}>
                    <input
                      type="checkbox"
                      checked={!isRemoved}
                      disabled={lastRemaining}
                      onChange={() => toggleModalityRemoval(m.modality_key)}
                    />
                    <span style={{ fontWeight: 600, color: isRemoved ? "#991b1b" : "#0f172a" }}>
                      {m.display_name}
                    </span>
                  </span>
                  <span className="tabular-nums" style={{ fontSize: "0.75rem", color: isRemoved ? "#b91c1c" : "#0f4c81", fontWeight: 700 }}>
                    {isRemoved ? "Masked (0%)" : `${m.influence_pct.toFixed(1)}% weight`}
                  </span>
                </label>
              );
            })}
          </div>
        </div>

        <div style={{ border: "1px solid #e2e8f0", borderRadius: 10, padding: "0.9rem", background: "#f8fafc" }}>
          <div style={{ fontSize: "0.8rem", fontWeight: 700, color: "#0f172a", marginBottom: "0.45rem" }}>
            2. Perturb Biomarker / Tabular Values
          </div>
          {adjustableFeatures.length === 0 ? (
            <p style={{ margin: 0, fontSize: "0.78rem", color: "#64748b" }}>
              Imaging-only case: no structured clinical/EHR/genomic table attached for slider overrides. Use modality removal controls on the left.
            </p>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: "0.65rem" }}>
              {adjustableFeatures.map((f) => {
                const isModRemoved = removedModalities.includes(f.modalityKey);
                const val = featureEdits[f.key] ?? f.baseVal;
                const span = Math.max(Math.abs(f.baseVal) * 0.6, 2.0);
                const minV = Number((f.baseVal - span).toFixed(2));
                const maxV = Number((f.baseVal + span).toFixed(2));
                return (
                  <div key={f.key} style={{ opacity: isModRemoved ? 0.45 : 1 }}>
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.76rem", marginBottom: 2 }}>
                      <span style={{ fontWeight: 600, color: "#334155" }}>{f.label}</span>
                      <span className="tabular-nums" style={{ fontWeight: 700, color: "#0f4c81" }}>
                        {val.toFixed(2)} <span style={{ color: "#64748b", fontWeight: 400 }}>(orig {f.baseVal.toFixed(2)})</span>
                      </span>
                    </div>
                    <input
                      type="range"
                      min={minV}
                      max={maxV}
                      step={Number(((maxV - minV) / 40).toFixed(3)) || 0.1}
                      disabled={isModRemoved}
                      value={val}
                      onChange={(e) =>
                        setFeatureEdits((prev) => ({ ...prev, [f.key]: Number(e.target.value) }))
                      }
                      style={{ width: "100%" }}
                      aria-label={`Adjust ${f.label}`}
                    />
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>

      {simError && (
        <div
          role="alert"
          style={{
            border: "1px solid #fecaca",
            background: "#fef2f2",
            color: "#991b1b",
            borderRadius: 8,
            padding: "0.65rem 0.85rem",
            fontSize: "0.82rem",
          }}
        >
          {simError}
        </div>
      )}

      {simResult && (
        <div style={{ border: "1px solid #bae6fd", background: "#f0f9ff", borderRadius: 10, padding: "0.95rem 1rem" }}>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))", gap: "0.75rem", marginBottom: "0.75rem" }}>
            <div style={{ background: "#ffffff", borderRadius: 8, padding: "0.7rem 0.85rem", border: "1px solid #e2e8f0" }}>
              <div style={{ fontSize: "0.7rem", fontWeight: 700, color: "#64748b", textTransform: "uppercase" }}>Before Simulation</div>
              <div style={{ fontSize: "0.98rem", fontWeight: 800, color: "#0f172a" }}>{baseline.prediction}</div>
              <div className="tabular-nums" style={{ fontSize: "0.8rem", color: "#475569" }}>
                Confidence: {baseline.confidence_pct.toFixed(1)}% &bull; &sigma;={baseline.mc_std.toFixed(3)}
              </div>
            </div>

            <div style={{ background: "#ffffff", borderRadius: 8, padding: "0.7rem 0.85rem", border: "1px solid #93c5fd" }}>
              <div style={{ fontSize: "0.7rem", fontWeight: 700, color: "#1d4ed8", textTransform: "uppercase" }}>After Simulation</div>
              <div style={{ fontSize: "0.98rem", fontWeight: 800, color: "#1e3a8a" }}>{simResult.new_prediction}</div>
              <div className="tabular-nums" style={{ fontSize: "0.8rem", color: "#1e40af" }}>
                Confidence: {simResult.confidence_pct.toFixed(1)}% &bull; &sigma;={simResult.after.mc_std.toFixed(3)}
              </div>
            </div>

            <div style={{ background: "#ffffff", borderRadius: 8, padding: "0.7rem 0.85rem", border: "1px solid #e2e8f0" }}>
              <div style={{ fontSize: "0.7rem", fontWeight: 700, color: "#64748b", textTransform: "uppercase" }}>Simulated Delta</div>
              <div
                className="tabular-nums"
                style={{
                  fontSize: "1.15rem",
                  fontWeight: 800,
                  color: simResult.difference < 0 ? "#059669" : simResult.difference > 0 ? "#b45309" : "#0f172a",
                }}
              >
                {simResult.difference >= 0 ? "+" : ""}
                {simResult.difference.toFixed(1)} pp
              </div>
              <div style={{ fontSize: "0.75rem", color: "#475569" }}>{simResult.after.triage_tier}</div>
            </div>
          </div>

          <p style={{ margin: "0 0 0.45rem", fontSize: "0.84rem", color: "#0f172a", lineHeight: 1.45 }}>
            {mode === "clinician" ? simResult.clinician_explanation : simResult.researcher_explanation}
          </p>
          <div style={{ fontSize: "0.74rem", color: "#475569" }}>{simResult.safety_notice}</div>
        </div>
      )}
    </div>
  );
}
