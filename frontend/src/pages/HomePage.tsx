import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { base64ToFile, fetchBenchmarks, fetchHealth, fetchPreset, runPrediction } from "../services/api";
import { PageSkeleton, RetryableError } from "../components/ErrorBoundary";
import type { BenchmarksResponse, HealthResponse, PredictResponse } from "../types";

type PreviewTab = "analysis" | "gating" | "xai" | "calibration";

const SCENARIOS = [
  {
    tag: "Complete Workup",
    title: "Multi-Exam Patient Assessment",
    copy: "When pathology, MRI, EHR, and genomic data are all present, MammoSense dynamically weights each exam by signal quality.",
  },
  {
    tag: "Missing Lab Reports",
    title: "Zero-Crash Incomplete Records",
    copy: "When genomic panels or contrast MRIs are absent, absent slots are masked to 0% weight instead of corrupting predictions.",
  },
  {
    tag: "Ultrasound Screening",
    title: "Diagnostic B-Mode Support",
    copy: "Evaluates breast ultrasound scans standalone or alongside mammograms while highlighting suspicious regions with Grad-CAM.",
  },
  {
    tag: "Research Audit",
    title: "Strict Leakage-Free Validation",
    copy: "Every number originates from held-out unseen patients, 5-fold stratified cross-validation, and verified unit tests.",
  },
];

const PIPELINE_STAGES = [
  {
    num: "01",
    title: "Upload Available Inputs",
    short: "Any 1–7 clinical or imaging sources",
    detail: "Clinicians submit whichever mammograms, ultrasounds, histopathology tiles, MRI slices, clinical biomarkers, or genomic CSV rows are currently on hand.",
  },
  {
    num: "02",
    title: "Smart Gating (Mᵢ)",
    short: "Strict 0% influence for missing scans",
    detail: "An explicit binary availability mask M_i suppresses absent inputs to negative infinity before softmax attention, ensuring w_k = 0.00 identically.",
  },
  {
    num: "03",
    title: "Calibrated Risk & Triage",
    short: "Aligned probability + agreement check",
    detail: "Post-hoc Temperature Scaling aligns risk estimates with reality while 20-pass MC checks flag uncertain cases for human specialist review.",
  },
  {
    num: "04",
    title: "Visual Evidence & Next Step",
    short: "Grad-CAM maps, SHAP & clear action",
    detail: "Every assessment delivers plain-English triage guidance backed by visual scan heatmaps and top lab feature drivers.",
  },
];

const FAQS = [
  {
    q: "What is MammoSense?",
    a: "MammoSense is a research multimodal breast cancer clinical decision support platform uniting radiology, histopathology, clinical records, and genomics behind a single missing-data-resilient model.",
  },
  {
    q: "How does it handle missing scans?",
    a: "Trained with stochastic Modality Dropout, MammoSense masks missing slots prior to attention weighting so unavailable tests receive strictly 0% influence while active modalities re-normalize cleanly.",
  },
  {
    q: "Is it a replacement for a doctor?",
    a: "No. MammoSense is strictly a research decision-support prototype. Borderline or incomplete evaluations are automatically escalated to senior radiologists and multidisciplinary tumor boards.",
  },
  {
    q: "How was it validated?",
    a: "Unpaired screening cohorts are evaluated independently on patient-disjoint held-out test sets, while multi-modality fusion and missing-modality drops are evaluated via 5-fold patient-level CV on the paired TCGA-BRCA (N = 122) cohort.",
  },
  {
    q: "Can it run without a GPU?",
    a: "Yes. Heavy unimodal microarray parameters (14.11M) are detached so the unified fusion core (85,638 parameters, 0.327 MB) executes in ~1.6 ms mean latency on standard CPUs.",
  },
];

export function HomePage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [bench, setBench] = useState<BenchmarksResponse | null>(null);
  const [livePreview, setLivePreview] = useState<PredictResponse | null>(null);
  const [previewPid, setPreviewPid] = useState<string>("");
  const [loading, setLoading] = useState(true);
  const [previewLoading, setPreviewLoading] = useState(false);
  const [err, setErr] = useState<string | null>(null);

  const [activeTab, setActiveTab] = useState<PreviewTab>("analysis");
  const [activeStage, setActiveStage] = useState<number>(1);
  const [openFaq, setOpenFaq] = useState<number | null>(0);

  const loadLivePreviewCase = useCallback(async () => {
    setPreviewLoading(true);
    try {
      const preset = await fetchPreset("tcga_missing");
      setPreviewPid(preset.patient_id);
      const imgs: Partial<Record<"histopathology", File>> = {};
      for (const im of preset.images) {
        if (im.modality_key === "histopathology") {
          imgs.histopathology = base64ToFile(im.base64_data, im.filename, im.content_type);
        }
      }
      const pred = await runPrediction({
        taskType: preset.task_type,
        demoMode: true,
        imageFiles: imgs,
        rnaCnvText: preset.rna_cnv_data ? JSON.stringify(preset.rna_cnv_data) : "",
      });
      setLivePreview(pred);
    } catch {
      // Non-fatal: hero stays clean even if preview inference isn't reached
    } finally {
      setPreviewLoading(false);
    }
  }, []);

  const loadData = useCallback(() => {
    setLoading(true);
    setErr(null);
    Promise.all([fetchHealth(), fetchBenchmarks()])
      .then(([h, b]) => {
        setHealth(h);
        setBench(b);
        void loadLivePreviewCase();
      })
      .catch((e) => setErr(e instanceof Error ? e.message : "Backend offline"))
      .finally(() => setLoading(false));
  }, [loadLivePreviewCase]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const rawCal = bench?.calibration_uncertainty_summary.find((r) =>
    String(r.state).toLowerCase().includes("uncalibrated")
  );
  const scaledCal = bench?.calibration_uncertainty_summary.find((r) =>
    String(r.state).toLowerCase().includes("temperature")
  );
  const eceImprovePct =
    rawCal && scaledCal && Number(calRatio(rawCal.ece)) > 0
      ? Math.round(((Number(rawCal.ece) - Number(scaledCal.ece)) / Number(rawCal.ece)) * 100)
      : null;

  const dropHisto = bench?.missing_modality_ablations.find(
    (r) => r.model_id === "proposed_7mod" && r.scenario === "drop_histopathology"
  );
  const dropRna = bench?.missing_modality_ablations.find(
    (r) => r.model_id === "proposed_7mod" && r.scenario === "drop_rna_cnv"
  );
  const faithMax = bench?.faithfulness_ablation.find((r) =>
    String(r.perturbation).includes("w_max")
  );

  return (
    <div>
      {/* 1. HERO SECTION */}
      <section className="saas-section">
        <div className="hero-split">
          <div>
            <span className="hero-eyebrow">Clinical AI Decision Support</span>
            <h1 className="hero-title" style={{ marginTop: "0.85rem" }}>
              One connected AI framework. Resilient even when scans are missing.
            </h1>
            <p className="hero-lead">
              MammoSense turns whichever radiology scans, pathology slides, or lab records a patient arrives with into calibrated triage and visual clinical evidence—safely ignoring missing exams.
            </p>
            <div style={{ display: "flex", gap: "0.85rem", flexWrap: "wrap", marginTop: "1.6rem" }}>
              <Link to="/analyze?mode=sample" className="btn btn-navy btn-lg">
                Use Sample Data (Live Demo)
              </Link>
              <Link to="/analyze?mode=upload" className="btn btn-lg">
                Upload Your Own Data
              </Link>
              <Link to="/research" className="btn btn-lg">
                Explore Research
              </Link>
            </div>

            {/* 3 Concise Proof Badges */}
            <div className="proof-strip">
              <div className="proof-badge-item">
                <strong>7 Modalities</strong>
                <span>Accepts any available subset</span>
              </div>
              <div className="proof-badge-item">
                <strong className="tabular-nums">
                  ~{health?.cpu_mean_ms?.toFixed(2) ?? "1.58"} ms
                </strong>
                <span>Lightweight CPU inference</span>
              </div>
              <div className="proof-badge-item">
                <strong>Zero Leakage</strong>
                <span>Patient-disjoint 5-fold CV</span>
              </div>
            </div>
          </div>

          {/* Framed Browser Mockup showing Real Held-Out Case Output */}
          <div className="browser-frame" aria-label="Live case result preview">
            <div className="browser-chrome">
              <div className="browser-dots" aria-hidden="true">
                <span /><span /><span />
              </div>
              <div className="browser-url">mammosense.app/demo-preview</div>
            </div>
            <div className="browser-body">
              {err ? (
                <RetryableError message={err} onRetry={loadData} />
              ) : previewLoading || loading || !livePreview ? (
                <PageSkeleton cards={1} />
              ) : (
                <div>
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
                    <span className={`triage-badge ${livePreview.triage_code}`}>
                      {livePreview.triage_action_headline.replace("Action Required: ", "")}
                    </span>
                    <span className="tech-pill tabular-nums" style={{ marginTop: 0 }}>
                      DEMO DATA · Held-Out TCGA Preset: {previewPid}
                    </span>
                  </div>
                  <div style={{ fontSize: "0.71rem", color: "#64748b", marginTop: "0.35rem" }}>
                    Public evaluation demonstration from local held-out test cohorts — not a live patient record or medical diagnosis.
                  </div>

                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "baseline", marginTop: "0.95rem" }}>
                    <div>
                      <div style={{ fontSize: "0.75rem", color: "#64748b", fontWeight: 600 }}>
                        Assessment Summary (MRI &amp; EHR Omitted)
                      </div>
                      <div style={{ fontSize: "1.05rem", fontWeight: 700, color: "#0f172a" }}>
                        {livePreview.triage_risk_band}
                      </div>
                    </div>
                    <div className="tabular-nums" style={{ fontSize: "1.75rem", fontWeight: 800, color: "#0f172a" }}>
                      {(livePreview.calibrated_probability * 100).toFixed(1)}%
                    </div>
                  </div>

                  <div style={{ marginTop: "1rem", paddingTop: "0.85rem", borderTop: "1px solid #e2e8f0" }}>
                    <div style={{ fontSize: "0.74rem", fontWeight: 700, color: "#64748b", marginBottom: "0.45rem", textTransform: "uppercase", letterSpacing: "0.05em" }}>
                      Verified Attention Gate Weights
                    </div>
                    {livePreview.modality_breakdown
                      .filter((m) => ["histopathology", "mri", "ehr", "rna_cnv"].includes(m.modality_key))
                      .map((m) => (
                        <div key={m.modality_key} style={{ display: "grid", gridTemplateColumns: "155px 1fr 90px", gap: "0.5rem", alignItems: "center", fontSize: "0.77rem", padding: "0.26rem 0" }}>
                          <span style={{ color: m.present ? "#0f172a" : "#94a3b8", fontWeight: m.present ? 600 : 400 }}>
                            {m.display_name.split(" (")[0]}
                          </span>
                          <div className="weight-track">
                            <div className="weight-fill" style={{ width: `${m.influence_pct}%` }} />
                          </div>
                          <span className="tabular-nums" style={{ textAlign: "right", color: m.present ? "#0f172a" : "#94a3b8", fontWeight: 600 }}>
                            {m.present ? `${m.influence_pct.toFixed(1)}%` : "0% (Ignored)"}
                          </span>
                        </div>
                      ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        </div>
      </section>

      {/* 2. BUILT FOR EVERY CLINICAL SCENARIO */}
      <section className="saas-section" aria-label="Clinical scenarios">
        <div className="section-header-center">
          <h2 className="section-h2">Built for every clinical scenario</h2>
          <p className="section-sub">
            Whether a patient arrives with a complete multi-omic workup or a single screening scan, MammoSense adapts cleanly.
          </p>
        </div>
        <div className="grid-4">
          {SCENARIOS.map((sc) => (
            <div className="saas-card" key={sc.tag}>
              <span className="tech-pill" style={{ marginTop: 0, marginBottom: "0.55rem" }}>{sc.tag}</span>
              <h3 className="card-h">{sc.title}</h3>
              <p className="card-sub" style={{ marginBottom: 0 }}>{sc.copy}</p>
            </div>
          ))}
        </div>
      </section>

      {/* 3. SEE THE WORK BEHIND THE INTERFACE (INTERACTIVE TABBED WORKSPACE PREVIEW) */}
      <section className="saas-section" aria-label="Interactive workspace preview">
        <div className="section-header-center">
          <h2 className="section-h2">See the work behind the interface</h2>
          <p className="section-sub">
            Explore how each safeguard transforms incomplete hospital inputs into trustworthy clinical outputs.
          </p>
        </div>

        <div className="saas-card">
          <div className="tab-pill-bar" role="tablist" aria-label="Platform capabilities">
            {(
              [
                ["analysis", "Live Analysis"],
                ["gating", "Missing-Modality Check"],
                ["xai", "Visual Evidence (XAI)"],
                ["calibration", "Calibration & Triage"],
              ] as Array<[PreviewTab, string]>
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                role="tab"
                aria-selected={activeTab === id}
                className={`tab-pill ${activeTab === id ? "is-active" : ""}`}
                onClick={() => setActiveTab(id)}
              >
                {label}
              </button>
            ))}
          </div>

          <div style={{ marginTop: "1.25rem" }}>
            {activeTab === "analysis" && (
              <div className="grid-2" style={{ alignItems: "center" }}>
                <div>
                  <h3 className="card-h">Instant Plain-English Clinical Scoring</h3>
                  <p className="card-sub" style={{ marginBottom: "0.75rem" }}>
                    Upload any subset of scans or CSV lab rows and receive a clear recommendation, likelihood estimate, and agreement check in real time.
                  </p>
                  <Link to="/analyze" className="btn btn-navy">Open Live Analyzer &rarr;</Link>
                </div>
                <div className="preview-well">
                  <div className="tabular-nums" style={{ fontWeight: 700, color: "#0f172a" }}>
                    {livePreview
                      ? `${livePreview.triage_action_headline.replace("Action Required: ", "")} · ${(livePreview.calibrated_probability * 100).toFixed(1)}% Likelihood`
                      : "Calibrated 3-Tier Triage + Visual Evidence"}
                  </div>
                  <div style={{ fontSize: "0.82rem", color: "#475569", marginTop: "0.3rem" }}>
                    {livePreview
                      ? `${livePreview.active_modality_count} of 7 sources evaluated in ${livePreview.inference_latency_ms.toFixed(0)} ms`
                      : "Tested live against PyTorch checkpoints on local CPU."}
                  </div>
                </div>
              </div>
            )}

            {activeTab === "gating" && (
              <div className="grid-2" style={{ alignItems: "center" }}>
                <div>
                  <h3 className="card-h">Verified Zero-Leakage Missing Data Masking</h3>
                  <p className="card-sub" style={{ marginBottom: "0.75rem" }}>
                    Missing lab tests or scans receive strictly 0% attention weight so absent exams never distort active measurements.
                  </p>
                  <span className="tech-pill tabular-nums">
                    Retains {dropHisto ? `${Number(dropHisto.auc_retention_pct).toFixed(1)}%` : "99.7%"} without SVS &middot; AUC {dropRna ? Number(dropRna.roc_auc).toFixed(3) : "0.620"} without RNA
                  </span>
                </div>
                <div className="preview-well">
                  <div style={{ fontWeight: 700 }}>Not Provided &mdash; Safely Ignored (0% influence)</div>
                  <div style={{ fontSize: "0.82rem", color: "#475569", marginTop: "0.3rem" }}>
                    Mask M_k = 0 forces w_k = 0.00 before softmax normalization across every possible 1–7 subset.
                  </div>
                </div>
              </div>
            )}

            {activeTab === "xai" && (
              <div className="grid-2" style={{ alignItems: "center" }}>
                <div>
                  <h3 className="card-h">Tissue Heatmaps &amp; Biomarker Drivers</h3>
                  <p className="card-sub" style={{ marginBottom: "0.75rem" }}>
                    Every prediction pairs spatial Grad-CAM/Grad-CAM++ overlays with SHAP biomarker bars whose faithfulness is verified quantitatively.
                  </p>
                  <span className="tech-pill tabular-nums">
                    Top-cue ablation shift |&Delta;P| = {faithMax ? Number(faithMax.mean_abs_delta_p).toFixed(3) : "0.305"}
                  </span>
                </div>
                <div className="preview-well">
                  <div style={{ fontWeight: 700 }}>Visual Evidence Grounded in Real Gradients</div>
                  <div style={{ fontSize: "0.82rem", color: "#475569", marginTop: "0.3rem" }}>
                    Removing the highest-weighted modality alters risk {faithMax ? `${faithMax.decision_flip_rate_pct}%` : "36.1%"} of the time versus &lt;1% for the lowest cue.
                  </div>
                </div>
              </div>
            )}

            {activeTab === "calibration" && (
              <div className="grid-2" style={{ alignItems: "center" }}>
                <div>
                  <h3 className="card-h">Calibrated Confidence &amp; Safe Escalation</h3>
                  <p className="card-sub" style={{ marginBottom: "0.75rem" }}>
                    Post-hoc Temperature Scaling cuts probability miscalibration while 20-pass checks defer uncertain cases directly to specialists.
                  </p>
                  <span className="tech-pill tabular-nums">
                    {eceImprovePct != null ? `${eceImprovePct}% More Reliable Probabilities` : "63% More Reliable"} &middot; ECE {rawCal ? Number(rawCal.ece).toFixed(3) : "0.341"} &rarr; {scaledCal ? Number(scaledCal.ece).toFixed(3) : "0.125"}
                  </span>
                </div>
                <div className="preview-well">
                  <div style={{ fontWeight: 700 }}>Specialist Review Recommended on Borderline Inputs</div>
                  <div style={{ fontSize: "0.82rem", color: "#475569", marginTop: "0.3rem" }}>
                    High-disagreement predictions route automatically to Tier 3 Specialist / MDT escalation.
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      </section>

      {/* 4. COMPLETE 4-STAGE PIPELINE (01 -> 04 NUMBERED LIFECYCLE) */}
      <section className="saas-section" aria-label="4-Stage Pipeline">
        <div className="section-header-center">
          <h2 className="section-h2">The Complete 4-Stage Pipeline</h2>
          <p className="section-sub">Click any stage below to inspect how data flows safely from intake to clinician review.</p>
        </div>

        <div className="grid-4">
          {PIPELINE_STAGES.map((st, idx) => (
            <button
              key={st.num}
              type="button"
              className={`flow-stage-card ${activeStage === idx ? "is-selected" : ""}`}
              onClick={() => setActiveStage(idx)}
            >
              <div style={{ fontSize: "1.15rem", fontWeight: 800, color: "#1e3a8a" }}>{st.num}</div>
              <div style={{ fontSize: "0.96rem", fontWeight: 700, color: "#0f172a", marginTop: "0.35rem" }}>
                {st.title}
              </div>
              <div style={{ fontSize: "0.8rem", color: "#64748b", marginTop: "0.25rem" }}>
                {st.short}
              </div>
            </button>
          ))}
        </div>

        <div className="takeaway-callout" style={{ marginTop: "1rem", marginBottom: 0 }}>
          <strong>Stage {PIPELINE_STAGES[activeStage].num} &mdash; {PIPELINE_STAGES[activeStage].title}:</strong>{" "}
          {PIPELINE_STAGES[activeStage].detail}
        </div>
      </section>

      {/* 5. FAQ ACCORDION */}
      <section className="saas-section" aria-label="Frequently asked questions">
        <div className="section-header-center">
          <h2 className="section-h2">Frequently Asked Questions</h2>
          <p className="section-sub">Plain-English answers for clinicians, evaluators, and technical reviewers.</p>
        </div>

        <div style={{ maxWidth: "840px", margin: "0 auto", display: "flex", flexDirection: "column", gap: "0.75rem" }}>
          {FAQS.map((item, idx) => {
            const isOpen = openFaq === idx;
            return (
              <div className="saas-card" style={{ padding: "1.1rem 1.35rem", marginTop: 0 }} key={item.q}>
                <button
                  type="button"
                  className="accordion-trigger"
                  aria-expanded={isOpen}
                  onClick={() => setOpenFaq(isOpen ? null : idx)}
                >
                  <span style={{ fontWeight: 700, fontSize: "0.94rem" }}>{item.q}</span>
                  <span className="tech-pill" style={{ marginTop: 0 }}>{isOpen ? "−" : "+"}</span>
                </button>
                {isOpen && (
                  <p style={{ margin: "0.75rem 0 0 0", fontSize: "0.86rem", color: "#475569", lineHeight: 1.6 }}>
                    {item.a}
                  </p>
                )}
              </div>
            );
          })}
        </div>
      </section>

      {/* FINAL CTA BANNER */}
      <section className="saas-section">
        <div className="cta-banner">
          <div>
            <h2 style={{ margin: 0, fontSize: "1.45rem", fontWeight: 800, color: "#ffffff" }}>
              Test MammoSense with a real held-out case.
            </h2>
            <p style={{ margin: "0.35rem 0 0 0", fontSize: "0.92rem", color: "#cbd5e1" }}>
              Evaluate complete records or omit modalities live to inspect real-time confidence adaptation and Grad-CAM heatmaps.
            </p>
          </div>
          <Link to="/analyze" className="btn btn-lg" style={{ background: "#ffffff", color: "#0f172a", borderColor: "#ffffff" }}>
            Try Live Analysis &rarr;
          </Link>
        </div>
      </section>
    </div>
  );
}

function calRatio(v: string | number | null): number {
  return typeof v === "number" ? v : Number(v ?? 0);
}
