import { useEffect, useMemo, useState } from "react";
import type { DemoCaseListItem } from "../types";
import { formatModalityLabel } from "../utils/validators";

interface SampleCaseModalProps {
  open: boolean;
  cases: DemoCaseListItem[];
  loading: boolean;
  busyCaseId: string | null;
  onClose: () => void;
  onLoadIntoPanels: (demoCaseId: string) => void;
  onRunDemo: (demoCaseId: string) => void;
}

export function SampleCaseModal({
  open,
  cases,
  loading,
  busyCaseId,
  onClose,
  onLoadIntoPanels,
  onRunDemo,
}: SampleCaseModalProps) {
  const [search, setSearch] = useState("");
  const [taskFilter, setTaskFilter] = useState<"all" | "diagnosis" | "t_stage">("all");
  const [previewId, setPreviewId] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return cases.filter((c) => {
      if (taskFilter !== "all" && c.task_type !== taskFilter) return false;
      if (!q) return true;
      return [
        c.patient_tag,
        c.title,
        c.subtitle,
        c.prediction_type ?? "",
        c.difficulty ?? "",
        c.research_capability,
        ...c.available_modalities,
      ]
        .join(" ")
        .toLowerCase()
        .includes(q);
    });
  }, [cases, search, taskFilter]);

  if (!open) return null;

  return (
    <div
      className="saas-modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="sample-modal-title"
      onClick={onClose}
    >
      <div className="saas-modal-panel" onClick={(e) => e.stopPropagation()}>
        <div className="saas-modal-header">
          <div>
            <span
              className="status-badge is-created"
              style={{ background: "#fef3c7", color: "#92400e", borderColor: "#fde68a", marginBottom: "0.35rem" }}
            >
              Synthetic Demo Data - Not For Clinical Use
            </span>
            <h2 id="sample-modal-title" style={{ margin: 0, fontSize: "1.2rem", fontWeight: 800, color: "#0f172a" }}>
              Select a Sample Case ({cases.length} Curated Scenarios)
            </h2>
            <p style={{ margin: "0.2rem 0 0", fontSize: "0.82rem", color: "#475569" }}>
              Choose any synthetic patient encounter backed by real held-out test inputs to execute live PyTorch inference.
            </p>
          </div>
          <button type="button" className="btn btn-xs" onClick={onClose} aria-label="Close sample modal">
            Close ✕
          </button>
        </div>

        <div className="saas-modal-body">
          <div style={{ display: "flex", gap: "0.65rem", flexWrap: "wrap", alignItems: "center", marginBottom: "1rem" }}>
            <input
              type="search"
              className="input-field"
              style={{ flex: "1 1 240px", marginBottom: 0 }}
              placeholder="Search Patient A–J, MRI, ultrasound, screening, T-stage..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              aria-label="Filter sample cases"
            />
            <div className="tab-pill-bar" role="group" aria-label="Filter sample cases by task">
              {(
                [
                  ["all", "All Cases"],
                  ["diagnosis", "Screening"],
                  ["t_stage", "TCGA T-Stage"],
                ] as const
              ).map(([val, label]) => (
                <button
                  key={val}
                  type="button"
                  className={`tab-pill ${taskFilter === val ? "is-active" : ""}`}
                  onClick={() => setTaskFilter(val)}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          {loading ? (
            <div style={{ padding: "2rem", textAlign: "center", color: "#475569" }}>
              Loading Sample Dataset Library...
            </div>
          ) : filtered.length === 0 ? (
            <div className="empty-state-box">No sample cases match your filter. Clear search to view all cases.</div>
          ) : (
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(275px, 1fr))", gap: "0.85rem" }}>
              {filtered.map((dc) => {
                const isPreviewOpen = previewId === dc.demo_case_id;
                const isBusy = busyCaseId === dc.demo_case_id;
                return (
                  <article
                    key={dc.demo_case_id}
                    className="saas-card"
                    style={{ padding: "0.95rem", display: "flex", flexDirection: "column", justifyContent: "space-between", gap: "0.65rem" }}
                  >
                    <div>
                      <div style={{ display: "flex", justifyContent: "space-between", gap: "0.35rem", flexWrap: "wrap", marginBottom: "0.35rem" }}>
                        <span className="status-badge" style={{ background: "#fef3c7", color: "#92400e", borderColor: "#fde68a" }}>
                          {dc.patient_tag} &bull; {dc.patient.demo_patient_id}
                        </span>
                        <span className="status-badge is-created">
                          {dc.difficulty ?? "Standard"}
                        </span>
                      </div>
                      <h3 style={{ margin: "0.15rem 0", fontSize: "0.95rem", fontWeight: 700, color: "#0f172a" }}>
                        {dc.patient.display_name}
                      </h3>
                      <div style={{ fontSize: "0.75rem", fontWeight: 600, color: "#0369a1", marginBottom: "0.3rem" }}>
                        Task: {dc.task_type.toUpperCase()} &bull; {dc.prediction_type ?? dc.research_capability}
                      </div>
                      <p style={{ margin: "0 0 0.5rem 0", fontSize: "0.78rem", color: "#475569" }}>
                        {dc.clinical_summary || dc.description}
                      </p>
                      <div style={{ fontSize: "0.73rem", color: "#334155", marginBottom: "0.45rem" }}>
                        <strong>Expected Signal:</strong> {dc.expected_prediction_hint || dc.research_capability}
                        {dc.expected_confidence_hint ? ` (${dc.expected_confidence_hint})` : ""}
                      </div>
                      <div style={{ display: "flex", flexWrap: "wrap", gap: "0.25rem" }}>
                        {dc.available_modalities.map((m) => (
                          <span key={m} className="status-badge is-done">
                            ✓ {formatModalityLabel(m)}
                          </span>
                        ))}
                      </div>

                      {isPreviewOpen && (
                        <div
                          style={{
                            marginTop: "0.6rem",
                            padding: "0.6rem 0.7rem",
                            background: "#f8fafc",
                            borderRadius: "8px",
                            border: "1px solid #e2e8f0",
                            fontSize: "0.74rem",
                            color: "#334155",
                          }}
                        >
                          <div>
                            <strong>Profile:</strong> Age {dc.patient.age_years}, {dc.patient.gender ?? "Female"} &bull; {dc.patient.clinical_profile}
                          </div>
                          {dc.patient.clinical_notes && (
                            <div style={{ marginTop: "0.2rem" }}>
                              <strong>Notes:</strong> {dc.patient.clinical_notes}
                            </div>
                          )}
                          <div style={{ marginTop: "0.2rem", color: "#64748b" }}>
                            <strong>Masked 0% Modalities:</strong>{" "}
                            {dc.missing_modalities.map(formatModalityLabel).join(", ") || "None"}
                          </div>
                        </div>
                      )}
                    </div>

                    <div style={{ display: "flex", gap: "0.35rem", flexWrap: "wrap" }}>
                      <button
                        type="button"
                        className="btn btn-xs"
                        onClick={() => setPreviewId(isPreviewOpen ? null : dc.demo_case_id)}
                      >
                        {isPreviewOpen ? "Hide Preview" : "Preview"}
                      </button>
                      <button
                        type="button"
                        className="btn btn-xs"
                        disabled={Boolean(busyCaseId)}
                        onClick={() => onLoadIntoPanels(dc.demo_case_id)}
                      >
                        Load Panels
                      </button>
                      <button
                        type="button"
                        className="btn btn-navy btn-xs"
                        style={{ flex: "1 1 auto" }}
                        disabled={Boolean(busyCaseId)}
                        onClick={() => onRunDemo(dc.demo_case_id)}
                      >
                        {isBusy ? "Running..." : "Run Demo →"}
                      </button>
                    </div>
                  </article>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
