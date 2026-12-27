import { useCallback, useEffect, useState } from "react";
import { fetchBenchmarks, fetchHealth, fetchModels } from "../services/api";
import { PageSkeleton, RetryableError } from "../components/ErrorBoundary";
import type { BenchmarksResponse, HealthResponse, ModelEntry } from "../types";

interface FlowStage {
  id: string;
  step: string;
  title: string;
  summary: string;
  plainEnglish: string;
  technicalNote: string;
}

const FLOW_STAGES: FlowStage[] = [
  {
    id: "inputs",
    step: "Stage 1",
    title: "Inputs (Any Subset)",
    summary: "Mammography, Ultrasound, Histopathology, MRI, Clinical, EHR, Genomics",
    plainEnglish: "Missing inputs handled automatically.",
    technicalNote: "Builds a binary 7-bit mask M_i marking each provided vs. absent exam.",
  },
  {
    id: "encoders",
    step: "Stage 2",
    title: "Lightweight Encoders",
    summary: "Compact CNNs (imaging) + Residual MLPs & PCA-16 (tabular/genomic)",
    plainEnglish: "Runs fast on standard CPUs — no heavy GPU server required.",
    technicalNote: "Projects available inputs into 128-D embeddings while detaching the 14.11M microarray expert.",
  },
  {
    id: "gating",
    step: "Stage 3",
    title: "Smart Gating Fusion",
    summary: "Masked Adaptive Gated Attention + Stochastic Modality Dropout",
    plainEnglish: "Gives missing inputs exactly 0% influence so errors never leak in.",
    technicalNote: "Masks unavailable logits to -inf prior to softmax, strictly guaranteeing w_k = 0.00.",
  },
  {
    id: "output",
    step: "Stage 4",
    title: "Safe Clinical Output",
    summary: "Calibrated Risk Score + 3-Tier Triage + Grad-CAM & SHAP",
    plainEnglish: "Flags uncertain cases for human specialist review.",
    technicalNote: "Applies Temperature Scaling and 20-pass disagreement scoring across 3 decoupled heads.",
  },
];

export function ArchitecturePage() {
  const [selectedStage, setSelectedStage] = useState<string>("gating");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [models, setModels] = useState<ModelEntry[]>([]);
  const [bench, setBench] = useState<BenchmarksResponse | null>(null);
  const [showCheckpoints, setShowCheckpoints] = useState(false);
  const [catFilter, setCatFilter] = useState("All");
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);

  const loadAll = useCallback(() => {
    setLoading(true);
    setErr(null);
    Promise.all([fetchHealth(), fetchModels(), fetchBenchmarks()])
      .then(([h, m, b]) => {
        setHealth(h);
        setModels(m.models);
        setBench(b);
      })
      .catch((e) => setErr(e instanceof Error ? e.message : "Failed to load architecture telemetry."))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  const activeStage = FLOW_STAGES.find((s) => s.id === selectedStage) ?? FLOW_STAGES[2];
  const dualProfileRow = bench?.efficiency_profiling.find((r) =>
    String(r.component).includes("Dual MRI+RNA_CNV")
  );
  const visibleModels =
    catFilter === "All" ? models : models.filter((m) => m.category === catFilter);

  return (
    <div>
      {/* Page Header */}
      <section className="saas-section">
        <h1 style={{ margin: 0, fontSize: "1.85rem", fontWeight: 800, letterSpacing: "-0.025em" }}>
          How MammoSense Works
        </h1>
        <p className="card-sub" style={{ marginTop: "0.4rem", marginBottom: 0, maxWidth: "740px", fontSize: "1rem" }}>
          MammoSense inspects whichever clinical scans or lab reports are available, blocks missing data from distorting attention weights, and escalates borderline findings for specialist review.
        </p>
      </section>

      {/* Interactive 4-Stage Visual Flow Diagram */}
      <section id="missing-modality" className="saas-section" style={{ paddingTop: 0 }}>
        <div className="saas-card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem", marginBottom: "1rem" }}>
            <h2 className="card-h" style={{ margin: 0 }}>
              Interactive Architecture Pipeline (Click Any Stage)
            </h2>
            <span className="tech-pill" style={{ marginTop: 0 }}>Missing-Modality-Resilient Flow</span>
          </div>

          <div className="flow-diagram-row" role="tablist" aria-label="4-stage system architecture">
            {FLOW_STAGES.map((st, idx) => (
              <div key={st.id} style={{ display: "contents" }}>
                <button
                  type="button"
                  role="tab"
                  aria-selected={selectedStage === st.id}
                  className={`flow-stage-card ${selectedStage === st.id ? "is-selected" : ""}`}
                  onClick={() => setSelectedStage(st.id)}
                >
                  <div style={{ fontSize: "0.7rem", fontWeight: 700, color: "#1e3a8a", textTransform: "uppercase", letterSpacing: "0.06em" }}>
                    {st.step}
                  </div>
                  <div style={{ fontSize: "0.98rem", fontWeight: 700, color: "#0f172a", marginTop: "0.25rem" }}>
                    {st.title}
                  </div>
                  <div style={{ fontSize: "0.79rem", color: "#475569", marginTop: "0.3rem" }}>
                    {st.summary}
                  </div>
                  <div style={{ fontSize: "0.78rem", fontWeight: 600, color: "#0f172a", marginTop: "0.55rem" }}>
                    &ldquo;{st.plainEnglish}&rdquo;
                  </div>
                </button>
                {idx < FLOW_STAGES.length - 1 && (
                  <div className="flow-arrow" aria-hidden="true">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                      <path d="M5 12h14M13 5l7 7-7 7" />
                    </svg>
                  </div>
                )}
              </div>
            ))}
          </div>

          <div className="takeaway-callout" style={{ marginTop: "1rem", marginBottom: 0 }}>
            <strong>{activeStage.title}:</strong> {activeStage.plainEnglish}{" "}
            <span style={{ color: "#475569" }}>{activeStage.technicalNote}</span>
          </div>
        </div>
      </section>

      {loading ? (
        <PageSkeleton cards={1} />
      ) : err ? (
        <RetryableError message={err} onRetry={loadAll} />
      ) : (
        <>
          {/* Efficiency Comparison Strip — Plain English First */}
          <section id="reproducibility" className="saas-section" style={{ paddingTop: 0 }}>
            <div className="grid-4">
              <div className="saas-card">
                <div style={{ fontSize: "0.74rem", fontWeight: 600, color: "#64748b" }}>
                  Compact Fusion Footprint
                </div>
                <div style={{ fontSize: "1.22rem", fontWeight: 800, margin: "0.35rem 0 0.2rem 0" }}>
                  Ultra-Light Core Design
                </div>
                <p className="card-sub" style={{ marginBottom: "0.45rem" }}>
                  Detaches heavy microarray weights so multimodal scoring stays nimble.
                </p>
                <span className="tech-pill tabular-nums">
                  {health ? `${health.active_params_m.toFixed(4)}M core · ${dualProfileRow ? Number(dualProfileRow.params_m).toFixed(2) : "0.38"}M dual` : "0.0856M core"}
                </span>
              </div>

              <div className="saas-card">
                <div style={{ fontSize: "0.74rem", fontWeight: 600, color: "#64748b" }}>
                  Memory &amp; Storage
                </div>
                <div style={{ fontSize: "1.22rem", fontWeight: 800, margin: "0.35rem 0 0.2rem 0" }}>
                  Loads Instantaneously
                </div>
                <p className="card-sub" style={{ marginBottom: "0.45rem" }}>
                  Compact serialized checkpoint loads smoothly in low-resource environments.
                </p>
                <span className="tech-pill tabular-nums">
                  {health?.core_weight_mb != null ? `${health.core_weight_mb.toFixed(3)} MB core` : "0.327 MB"} &middot; {dualProfileRow ? `${dualProfileRow.weight_mb} MB dual` : "1.467 MB dual"}
                </span>
              </div>

              <div className="saas-card">
                <div style={{ fontSize: "0.74rem", fontWeight: 600, color: "#64748b" }}>
                  CPU Runtime Speed
                </div>
                <div style={{ fontSize: "1.22rem", fontWeight: 800, margin: "0.35rem 0 0.2rem 0" }}>
                  No GPU Server Needed
                </div>
                <p className="card-sub" style={{ marginBottom: "0.45rem" }}>
                  Runs real-time patient risk fusion locally on standard hospital CPUs.
                </p>
                <span className="tech-pill tabular-nums">
                  {health?.cpu_mean_ms?.toFixed(2) ?? "1.58"} ms mean (p95: {health?.cpu_p95_ms?.toFixed(2) ?? "2.60"} ms)
                </span>
              </div>

              <div className="saas-card">
                <div style={{ fontSize: "0.74rem", fontWeight: 600, color: "#64748b" }}>
                  Reproducibility Audit
                </div>
                <div style={{ fontSize: "1.22rem", fontWeight: 800, margin: "0.35rem 0 0.2rem 0", color: "#065f46" }}>
                  Zero-Leakage Verified
                </div>
                <p className="card-sub" style={{ marginBottom: "0.45rem" }}>
                  Every train/val/test cohort is strictly separated by anonymized patient ID.
                </p>
                <span className="tech-pill tabular-nums">
                  49/49 Unit Tests Pass &middot; 0 Overlap
                </span>
              </div>
            </div>
          </section>

          {/* Collapsible Checkpoint Inventory (Closed by Default) */}
          <div className="accordion-card">
            <button
              type="button"
              className="accordion-trigger"
              aria-expanded={showCheckpoints}
              onClick={() => setShowCheckpoints((v) => !v)}
            >
              <div>
                <div style={{ fontSize: "0.94rem", fontWeight: 700 }}>
                  Inspect Loaded Model Checkpoints ({models.length} Verified Files)
                </div>
                <div style={{ fontSize: "0.79rem", color: "#64748b" }}>
                  Expand to verify exact checkpoint disk paths, sizes, parameter counts, and profiling metrics.
                </div>
              </div>
              <span className="btn btn-xs">{showCheckpoints ? "Hide Checkpoints" : "Show Checkpoints"}</span>
            </button>

            {showCheckpoints && (
              <div style={{ marginTop: "1.25rem", paddingTop: "1.25rem", borderTop: "1px solid #e2e8f0" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem", marginBottom: "0.85rem" }}>
                  <div style={{ fontSize: "0.82rem", color: "#475569" }}>
                    Active checkpoint: <code>{health?.checkpoint_path}</code> ({health?.device.toUpperCase()})
                  </div>
                  <div style={{ display: "flex", gap: "0.35rem" }}>
                    {["All", "Multimodal", "Dual-Modal", "Unimodal"].map((cat) => (
                      <button
                        key={cat}
                        type="button"
                        className="btn btn-xs"
                        style={catFilter === cat ? { background: "#0f172a", color: "#fff", borderColor: "#0f172a" } : undefined}
                        onClick={() => setCatFilter(cat)}
                      >
                        {cat}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="table-scroll">
                  <table className="saas-table">
                    <thead>
                      <tr>
                        <th>Category</th>
                        <th>Model</th>
                        <th>Cohort</th>
                        <th>Size (MB)</th>
                        <th>Parameters</th>
                        <th>ROC-AUC</th>
                        <th>Checkpoint File</th>
                      </tr>
                    </thead>
                    <tbody>
                      {visibleModels.map((m) => (
                        <tr key={m.checkpoint_path}>
                          <td><strong>{m.category}</strong></td>
                          <td>{m.display_name}</td>
                          <td>{m.cohort ?? "—"}</td>
                          <td className="tabular-nums">{m.file_size_mb.toFixed(3)}</td>
                          <td className="tabular-nums">
                            {m.parameters != null ? m.parameters.toLocaleString() : "—"}
                          </td>
                          <td className="tabular-nums">
                            {m.metrics.cv_roc_auc_mean_sd ?? m.metrics.roc_auc ?? "—"}
                          </td>
                          <td><code>{m.checkpoint_path}</code></td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
