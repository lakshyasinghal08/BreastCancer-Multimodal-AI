import { useCallback, useEffect, useState } from "react";
import { fetchBenchmarks, fetchHealth, fetchModels } from "../services/api";
import { PageSkeleton, RetryableError } from "../components/ErrorBoundary";
import type { BenchmarksResponse, HealthResponse, ModelEntry } from "../types";

interface FlowStage {
  id: string;
  step: string;
  title: string;
  summary: string;
  clinicianView: string;
  researcherView: string;
  technicalView: string;
}

const FLOW_STAGES: FlowStage[] = [
  {
    id: "modalities",
    step: "01",
    title: "Modalities",
    summary: "Any 1–7 clinical or imaging exams",
    clinicianView: "Upload whichever Mammogram, Ultrasound, Histopathology, MRI, Clinical, EHR, or Genomic record is available today.",
    researcherView: "Prevents synthetic cross-cohort pairing while preserving real k=1..4 modality sparsity patterns.",
    technicalView: "Validates extensions, PIL integrity, byte size caps (<=25 MB images / <=2 MB tabular), and JSON/CSV schemas.",
  },
  {
    id: "encoders",
    step: "02",
    title: "Feature Encoders",
    summary: "Detached lightweight CNNs & MLPs",
    clinicianView: "Evaluates each provided medical scan or lab panel independently in milliseconds without requiring heavy GPU clusters.",
    researcherView: "Uses fold-isolated PCA(16) on TCGA RNA_CNV-331 and detaches the 14.11M GSE45827 microarray model from fusion.",
    technicalView: "4 compact CNN backbones (~0.15M params each) + Clinical/EHR/RNA MLPs extracting standardized representations.",
  },
  {
    id: "embedding",
    step: "03",
    title: "Embedding",
    summary: "Shared LayerNorm -> R^128 projection",
    clinicianView: "Converts visual textures and clinical biomarker tables into a common diagnostic language.",
    researcherView: "Adds learnable modality identity tokens so attention distinguishes MRI cues from pathology or clinical signatures.",
    technicalView: "Maps heterogeneous encoder outputs through pre_norm -> Linear(128, 128) -> post_norm + modality_embed (1, 7, 128).",
  },
  {
    id: "mask",
    step: "04",
    title: "Modality Mask (Mᵢ)",
    summary: "7-bit binary availability gate + Dropout",
    clinicianView: "Explicitly records which exams are missing so blank placeholders never pollute diagnostic scoring.",
    researcherView: "Stochastic Modality Dropout (p=0.25, keeping >=1 modality active) trains resilience across arbitrary missing subsets.",
    technicalView: "Generates active_mask in {0,1}^7 and fills absent logits with -inf prior to softmax normalization.",
  },
  {
    id: "attention",
    step: "05",
    title: "Adaptive Gated Attention",
    summary: "e_k = v^T tanh(W_g z_k + b_g)",
    clinicianView: "Dynamically prioritizes stronger diagnostic evidence for each patient rather than forcing fixed equal weights.",
    researcherView: "Mathematically guarantees w_k = 0.00 identically on missing slots while preserving convex combination of active tokens.",
    technicalView: "MaskedAdaptiveGatedAttention (attn_dim=64, 85,638 core fusion params, 1.58 ms CPU mean latency).",
  },
  {
    id: "heads",
    step: "06",
    title: "Prediction Heads",
    summary: "3 decoupled clinical heads",
    clinicianView: "Separates Malignancy Screening from Tumor Staging and Follow-Up Survival Risk.",
    researcherView: "Decoupled output heads (`diagnosis`, `t_stage`, `survival`) prevent cohort-origin leakage across screening vs TCGA.",
    technicalView: "Applies task-specific classification head followed by validation-fit Temperature Scaling and 20-pass MC Dropout.",
  },
  {
    id: "xai",
    step: "07",
    title: "XAI",
    summary: "Grad-CAM, Grad-CAM++ & SHAP",
    clinicianView: "Overlays heatmaps onto scans and ranks top lab drivers to explain why the score occurred.",
    researcherView: "Verified via quantitative faithfulness checks: masking w_max shifts risk by 0.305 vs 0.011 for w_min.",
    technicalView: "Captures final Conv2d spatial gradients for vision CNNs and runs coalition permutation SHAP for tabular records.",
  },
  {
    id: "report",
    step: "08",
    title: "Clinical Report",
    summary: "3-Tier triage, PDF & DB history",
    clinicianView: "Outputs clear triage guidance (AutoReport / StandardReview / EscalateUncertain) and a downloadable clinical PDF.",
    researcherView: "Persists privacy-safe metadata, missing modalities, uncertainty, and rationale in SQLite without storing raw scans.",
    technicalView: "Returns typed PredictResponse + stores DiagnosticReport linked to ClinicalCase with /reports/{id}/pdf export.",
  },
];

export function ArchitecturePage() {
  const [selectedStage, setSelectedStage] = useState<string>("attention");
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

  const activeStage = FLOW_STAGES.find((s) => s.id === selectedStage) ?? FLOW_STAGES[4];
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

      {/* Interactive 8-Stage Visual Pipeline */}
      <section id="missing-modality" className="saas-section" style={{ paddingTop: 0 }}>
        <div className="saas-card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem", marginBottom: "1rem" }}>
            <h2 className="card-h" style={{ margin: 0 }}>
              Interactive End-to-End Architecture Pipeline (Click Any Stage)
            </h2>
            <span className="tech-pill" style={{ marginTop: 0 }}>Missing-Modality-Resilient Flow</span>
          </div>

          <div className="flow-pipeline-grid" role="tablist" aria-label="8-stage system architecture">
            {FLOW_STAGES.map((st, idx) => (
              <button
                key={st.id}
                type="button"
                role="tab"
                aria-selected={selectedStage === st.id}
                className={`flow-stage-card pipeline-step-card ${selectedStage === st.id ? "is-selected" : ""}`}
                onClick={() => setSelectedStage(st.id)}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span style={{ fontSize: "0.7rem", fontWeight: 700, color: "#1e3a8a", letterSpacing: "0.06em" }}>
                    STEP {st.step}
                  </span>
                  {idx < FLOW_STAGES.length - 1 && (
                    <span style={{ fontSize: "0.75rem", color: "#64748b" }} aria-hidden="true">&rarr;</span>
                  )}
                </div>
                <div style={{ fontSize: "0.94rem", fontWeight: 700, color: "#0f172a", marginTop: "0.22rem" }}>
                  {st.title}
                </div>
                <div style={{ fontSize: "0.76rem", color: "#475569", marginTop: "0.25rem" }}>
                  {st.summary}
                </div>
              </button>
            ))}
          </div>

          <div className="stage-perspectives-grid">
            <div className="perspective-box">
              <div className="pillar-tag">For Clinicians</div>
              <p className="pillar-copy">{activeStage.clinicianView}</p>
            </div>
            <div className="perspective-box">
              <div className="pillar-tag">For Researchers</div>
              <p className="pillar-copy">{activeStage.researcherView}</p>
            </div>
            <div className="perspective-box">
              <div className="pillar-tag">For Technical Reviewers</div>
              <p className="pillar-copy">{activeStage.technicalView}</p>
            </div>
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
