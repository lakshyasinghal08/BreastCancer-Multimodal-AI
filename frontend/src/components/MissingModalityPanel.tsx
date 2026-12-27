import type { ModalityBreakdownItem } from "../types";
import { formatModalityLabel } from "../utils/validators";

export function MissingModalityPanel({
  breakdown,
  availableModalities,
  missingModalities,
  availabilityMask,
}: {
  breakdown: ModalityBreakdownItem[];
  availableModalities: string[];
  missingModalities: string[];
  availabilityMask?: number[];
}) {
  const maskBits =
    availabilityMask && availabilityMask.length === 7
      ? availabilityMask
      : breakdown.map((b) => (b.present ? 1 : 0));

  return (
    <div className="saas-card" style={{ marginBottom: "1.2rem" }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "1rem", flexWrap: "wrap" }}>
        <div>
          <h2 className="card-h">Missing-Modality Intelligence &amp; Dynamic Gating</h2>
          <p className="card-sub" style={{ marginBottom: "0.85rem" }}>
            The model automatically adapts when some clinical information is unavailable. Absent modalities receive `-inf` masking before softmax so they contribute strictly <strong>0.00%</strong> decision weight without zero-padding distortion.
          </p>
        </div>
        {maskBits.length === 7 && (
          <div className="mask-pill-box" title="7-bit binary availability mask M_i">
            <span style={{ fontSize: "0.72rem", color: "#64748b", fontWeight: 700 }}>MASK Mᵢ</span>
            <code className="tabular-nums">[{maskBits.join(", ")}]</code>
          </div>
        )}
      </div>

      {/* Side-by-Side Available vs Missing Checklists */}
      <div className="patients-split-grid" style={{ marginBottom: "1.1rem" }}>
        <div className="modality-status-box is-available">
          <div className="modality-box-title">
            Available Modalities ({availableModalities.length})
          </div>
          {availableModalities.length === 0 ? (
            <div style={{ fontSize: "0.82rem", color: "#64748b" }}>None recorded.</div>
          ) : (
            <ul className="modality-checklist">
              {availableModalities.map((m) => (
                <li key={m}>
                  <span className="chk-ok" aria-hidden="true">&#10003;</span>{" "}
                  <span>{formatModalityLabel(m)}</span>
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="modality-status-box is-missing">
          <div className="modality-box-title">
            Missing / Masked Modalities ({missingModalities.length})
          </div>
          {missingModalities.length === 0 ? (
            <div style={{ fontSize: "0.82rem", color: "#065f46" }}>
              All 7 modalities provided.
            </div>
          ) : (
            <ul className="modality-checklist">
              {missingModalities.map((m) => (
                <li key={m}>
                  <span className="chk-warn" aria-hidden="true">&#9888;</span>{" "}
                  <span>{formatModalityLabel(m)} — Ignored (0.00% weight)</span>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      {/* Per-Slot Attention Distribution */}
      {breakdown.length > 0 && (
        <div style={{ display: "grid", gap: "0.62rem" }}>
          {breakdown.map((m) => (
            <div key={m.modality_key} className="attention-bar-row">
              <span style={{ fontWeight: m.present ? 700 : 500, color: m.present ? "#0f172a" : "#64748b" }}>
                {m.display_name}
              </span>
              <div className="attention-track">
                <div
                  className="attention-fill"
                  style={{
                    width: `${Math.min(100, Math.max(0, m.influence_pct))}%`,
                    background: m.present ? "#0f172a" : "#cbd5e1",
                  }}
                />
              </div>
              <span className="tabular-nums" style={{ fontSize: "0.8rem", fontWeight: 600, color: m.present ? "#0f172a" : "#64748b", textAlign: "right" }}>
                {m.present ? `${m.influence_pct.toFixed(1)}%` : "0.0% (Masked)"}
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
