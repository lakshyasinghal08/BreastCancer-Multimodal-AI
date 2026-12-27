export function CalibrationUncertaintyPanel({
  confidence,
  uncertainty,
  agreementPct,
  triageTier,
  riskBand,
  triageAction,
  temperatureUsed,
  predictiveEntropy,
  mutualInformation,
}: {
  confidence: number;
  uncertainty: number;
  agreementPct: number;
  triageTier: string;
  riskBand: string;
  triageAction: string;
  temperatureUsed?: number;
  predictiveEntropy?: number;
  mutualInformation?: number;
}) {
  const confPct = Math.round(confidence * 1000) / 10;
  const uncertaintyLevel =
    uncertainty <= 0.08 ? "Low Uncertainty" : uncertainty <= 0.14 ? "Moderate Uncertainty" : "High Uncertainty";
  const uncColor =
    uncertainty <= 0.08 ? "#065f46" : uncertainty <= 0.14 ? "#92400e" : "#9f1239";

  const tiers = [
    {
      key: "Tier 1",
      title: "Tier 1 — AutoReport",
      desc: "Consistent model agreement and clear probability margin.",
    },
    {
      key: "Tier 2",
      title: "Tier 2 — StandardReview",
      desc: "Moderate confidence; standard attending clinician correlation.",
    },
    {
      key: "Tier 3",
      title: "Tier 3 — EscalateUncertain",
      desc: "Borderline probability or high MC Dropout variance; defer to senior specialist / MDT.",
    },
  ];

  return (
    <div className="saas-card" style={{ marginBottom: "1.2rem" }}>
      <h2 className="card-h">Uncertainty, Calibration &amp; Clinical Triage Dashboard</h2>
      <p className="card-sub">
        Post-hoc Temperature Scaling aligns predicted risk probabilities while 20 stochastic Monte Carlo Dropout forward passes measure predictive stability.
      </p>

      <div className="patients-split-grid" style={{ marginBottom: "1rem" }}>
        {/* Calibrated Confidence Gauge */}
        <div className="gauge-card">
          <div className="kpi-label">Calibrated Prediction Confidence</div>
          <div style={{ display: "flex", alignItems: "baseline", gap: "0.6rem", marginTop: "0.25rem" }}>
            <span className="tabular-nums" style={{ fontSize: "1.75rem", fontWeight: 800, color: "#0f172a" }}>
              {confPct.toFixed(1)}%
            </span>
            <span style={{ fontSize: "0.84rem", fontWeight: 600, color: "#334155" }}>{riskBand}</span>
          </div>
          <div className="attention-track" style={{ marginTop: "0.55rem", height: "12px" }}>
            <div className="attention-fill" style={{ width: `${Math.min(100, Math.max(0, confPct))}%`, background: "#0f172a" }} />
          </div>
          <div style={{ fontSize: "0.77rem", color: "#64748b", marginTop: "0.45rem" }}>
            {temperatureUsed !== undefined ? `Validation-fit Temperature T = ${temperatureUsed.toFixed(2)}` : "Calibrated probability scale"}
          </div>
        </div>

        {/* MC Dropout Variability Indicator */}
        <div className="gauge-card">
          <div className="kpi-label">MC Dropout Variability (20 Passes)</div>
          <div style={{ display: "flex", alignItems: "baseline", gap: "0.6rem", marginTop: "0.25rem" }}>
            <span className="tabular-nums" style={{ fontSize: "1.75rem", fontWeight: 800, color: uncColor }}>
              &sigma; = {uncertainty.toFixed(4)}
            </span>
            <span style={{ fontSize: "0.84rem", fontWeight: 700, color: uncColor }}>{uncertaintyLevel}</span>
          </div>
          <div className="attention-track" style={{ marginTop: "0.55rem", height: "12px" }}>
            <div
              className="attention-fill"
              style={{ width: `${Math.min(100, Math.max(5, agreementPct))}%`, background: uncColor }}
            />
          </div>
          <div style={{ fontSize: "0.77rem", color: "#64748b", marginTop: "0.45rem" }}>
            <strong>{agreementPct.toFixed(1)}%</strong> model pass agreement
            {predictiveEntropy !== undefined && ` · Entropy ${predictiveEntropy.toFixed(3)}`}
            {mutualInformation !== undefined && ` · Epistemic MI ${mutualInformation.toFixed(4)}`}
          </div>
        </div>
      </div>

      {/* 3-Tier Clinical Triage Ladder */}
      <div style={{ fontSize: "0.78rem", fontWeight: 700, color: "#475569", marginBottom: "0.45rem" }}>
        Recommended Review Level: <span style={{ color: "#0f172a" }}>{triageAction}</span>
      </div>
      <div className="triage-ladder">
        {tiers.map((t) => {
          const active = triageTier.includes(t.key);
          return (
            <div key={t.key} className={`triage-step ${active ? "is-active" : ""}`}>
              <div style={{ fontWeight: 700, fontSize: "0.84rem" }}>{t.title}</div>
              <div style={{ fontSize: "0.76rem", color: active ? "#0f172a" : "#64748b", marginTop: "0.2rem" }}>
                {t.desc}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
