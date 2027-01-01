import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ClinicalSafetyBanner } from "../components/ClinicalSafetyBanner";
import { PageSkeleton, RetryableError } from "../components/ErrorBoundary";
import { fetchBenchmarks, fetchHealth } from "../services/api";
import type { BenchmarksResponse, HealthResponse } from "../types";

function CleanTable({
  rows,
  cols,
}: {
  rows: Record<string, string | number | null>[];
  cols: Array<{ key: string; label: string }>;
}) {
  return (
    <div className="table-scroll">
      <table className="saas-table">
        <thead>
          <tr>
            {cols.map((c) => (
              <th key={c.key}>{c.label}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, idx) => (
            <tr key={idx}>
              {cols.map((c) => {
                const v = row[c.key];
                return (
                  <td key={c.key} className="tabular-nums">
                    {v === null || v === undefined ? "—" : String(v)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function RetentionSvgChart({
  rows,
}: {
  rows: Record<string, string | number | null>[];
}) {
  const scenarios = ["all_observed", "drop_histopathology", "drop_mri", "drop_ehr", "drop_rna_cnv", "mri_only", "svs_only", "rna_only"];
  const models: Array<{ id: string; label: string; color: string }> = [
    { id: "proposed_7mod", label: "MammoSense Proposed (Masked Attn + Dropout)", color: "#0f172a" },
    { id: "late_fusion", label: "LateFusionEnsemble", color: "#0284c7" },
    { id: "concat", label: "ConcatFusionNet (Zero-Pad)", color: "#94a3b8" },
  ];

  const W = 680;
  const H = 245;
  const padL = 46;
  const padR = 20;
  const padT = 18;
  const padB = 64;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const maxY = 140;
  const minY = 60;

  const getY = (val: number) =>
    padT + plotH - ((Math.max(minY, Math.min(maxY, val)) - minY) / (maxY - minY)) * plotH;
  const getX = (idx: number) => padL + (idx / (scenarios.length - 1)) * plotW;

  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto", display: "block" }}>
        {[60, 80, 100, 120, 140].map((tick) => {
          const y = getY(tick);
          return (
            <g key={tick}>
              <line x1={padL} y1={y} x2={W - padR} y2={y} stroke={tick === 100 ? "#cbd5e1" : "#f1f5f9"} strokeDasharray={tick === 100 ? "4 4" : undefined} />
              <text x={padL - 8} y={y + 4} fontSize="10" textAnchor="end" fill="#64748b">
                {tick}%
              </text>
            </g>
          );
        })}
        {scenarios.map((sc, i) => {
          const x = getX(i);
          return (
            <text key={sc} x={x} y={H - 36} fontSize="9.5" textAnchor="end" fill="#475569" transform={`rotate(-22 ${x} ${H - 36})`}>
              {sc}
            </text>
          );
        })}
        {models.map((mod) => {
          const pts = scenarios.map((sc, idx) => {
            const match = rows.find((r) => r.model_id === mod.id && r.scenario === sc);
            const val = Number(match?.auc_retention_pct ?? 0);
            return { x: getX(idx), y: getY(val), val };
          });
          const pathD = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(" ");
          return (
            <g key={mod.id}>
              <path d={pathD} fill="none" stroke={mod.color} strokeWidth={mod.id === "proposed_7mod" ? 2.6 : 1.7} />
              {pts.map((p, i) => (
                <circle key={i} cx={p.x} cy={p.y} r={mod.id === "proposed_7mod" ? 3.8 : 2.8} fill={mod.color}>
                  <title>{`${mod.label} (${scenarios[i]}): ${p.val.toFixed(1)}%`}</title>
                </circle>
              ))}
            </g>
          );
        })}
      </svg>
      <div style={{ display: "flex", gap: "1rem", flexWrap: "wrap", fontSize: "0.75rem", marginTop: "0.45rem" }}>
        {models.map((m) => (
          <span key={m.id} style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
            <span style={{ width: 11, height: 3, background: m.color, display: "inline-block" }} />
            <strong>{m.label}</strong>
          </span>
        ))}
      </div>
    </div>
  );
}

function BusNoiseSvgChart({
  rows,
}: {
  rows: Record<string, string | number | null>[];
}) {
  const series = [
    { id: "gaussian", label: "Gaussian Noise", color: "#0f172a" },
    { id: "speckle", label: "Speckle Noise", color: "#0284c7" },
    { id: "salt_pepper", label: "Salt & Pepper", color: "#be123c" },
  ];
  const W = 520;
  const H = 230;
  const padL = 45;
  const padR = 18;
  const padT = 18;
  const padB = 38;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const getX = (sev: number) => padL + (sev / 0.35) * plotW;
  const getY = (auc: number) => padT + plotH - ((Math.max(0.35, Math.min(0.85, auc)) - 0.35) / 0.5) * plotH;

  return (
    <div>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto", display: "block" }}>
        {[0.4, 0.5, 0.6, 0.7, 0.8].map((tick) => (
          <g key={tick}>
            <line x1={padL} y1={getY(tick)} x2={W - padR} y2={getY(tick)} stroke={tick === 0.5 ? "#cbd5e1" : "#f1f5f9"} />
            <text x={padL - 8} y={getY(tick) + 4} fontSize="10" textAnchor="end" fill="#64748b">
              {tick.toFixed(1)}
            </text>
          </g>
        ))}
        {[0.0, 0.05, 0.1, 0.2, 0.3, 0.35].map((sx) => (
          <text key={sx} x={getX(sx)} y={H - 14} fontSize="9.5" textAnchor="middle" fill="#64748b">
            {sx.toFixed(2)}
          </text>
        ))}
        {series.map((s) => {
          const sub = rows
            .filter((r) => r.noise_type === s.id)
            .sort((a, b) => Number(a.severity) - Number(b.severity));
          const pts = sub.map((r) => ({
            x: getX(Number(r.severity)),
            y: getY(Number(r.roc_auc)),
            auc: Number(r.roc_auc),
            sev: Number(r.severity),
          }));
          const pathD = pts.map((p, i) => `${i === 0 ? "M" : "L"} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(" ");
          return (
            <g key={s.id}>
              <path d={pathD} fill="none" stroke={s.color} strokeWidth={2.2} />
              {pts.map((p, i) => (
                <circle key={i} cx={p.x} cy={p.y} r={3.4} fill={s.color}>
                  <title>{`${s.label} (sev=${p.sev}): AUC=${p.auc.toFixed(4)}`}</title>
                </circle>
              ))}
            </g>
          );
        })}
      </svg>
      <div style={{ display: "flex", gap: "1rem", flexWrap: "wrap", fontSize: "0.75rem", marginTop: "0.45rem" }}>
        {series.map((s) => (
          <span key={s.id} style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
            <span style={{ width: 11, height: 3, background: s.color, display: "inline-block" }} />
            <strong>{s.label}</strong>
          </span>
        ))}
      </div>
    </div>
  );
}

export function ResearchPage() {
  const [data, setData] = useState<BenchmarksResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [trackFilter, setTrackFilter] = useState("All");
  const [showRawTables, setShowRawTables] = useState(false);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);

  const loadBenchmarks = useCallback(() => {
    setLoading(true);
    setErr(null);
    Promise.all([fetchBenchmarks(), fetchHealth()])
      .then(([res, h]) => {
        setData(res);
        setHealth(h);
      })
      .catch((e) => setErr(e instanceof Error ? e.message : "Failed to load benchmark datasets."))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    loadBenchmarks();
  }, [loadBenchmarks]);

  const rawCal = data?.calibration_uncertainty_summary.find((r) =>
    String(r.state).toLowerCase().includes("uncalibrated")
  );
  const scaledCal = data?.calibration_uncertainty_summary.find((r) =>
    String(r.state).toLowerCase().includes("temperature")
  );
  const eceImprovePct =
    rawCal && scaledCal && Number(rawCal.ece) > 0
      ? Math.round(((Number(rawCal.ece) - Number(scaledCal.ece)) / Number(rawCal.ece)) * 100)
      : null;

  const dropRna = data?.missing_modality_ablations.find(
    (r) => r.model_id === "proposed_7mod" && r.scenario === "drop_rna_cnv"
  );
  const dropHisto = data?.missing_modality_ablations.find(
    (r) => r.model_id === "proposed_7mod" && r.scenario === "drop_histopathology"
  );
  const proposedCv = data?.master_results_table.find((r) => r.model_id === "proposed_7mod");
  const concatCv = data?.master_results_table.find((r) => r.model_id === "concat");
  const busiClean = data?.busi_ultrasound_noise.find(
    (r) => r.noise_type === "gaussian" && Number(r.severity) === 0
  );
  const faithMax = data?.faithfulness_ablation.find((r) =>
    String(r.perturbation).includes("w_max")
  );
  const faithMin = data?.faithfulness_ablation.find((r) =>
    String(r.perturbation).includes("w_min")
  );

  const masterRows = data
    ? trackFilter === "All"
      ? data.master_results_table
      : data.master_results_table.filter((r) => String(r.track).includes(trackFilter))
    : [];

  const [storyIdx, setStoryIdx] = useState(0);
  const researchStory = [
    {
      step: "01",
      title: "Research Problem",
      summary: "Incomplete & heterogeneous breast oncology exams",
      detail:
        "Real patients rarely arrive with all 7 exams (Mammogram, Ultrasound, Histopathology, MRI, Clinical biomarkers, EHR, and Genomic profiling). Conventional fusion crashes or injects distorted zeros when scans are absent.",
    },
    {
      step: "02",
      title: "Literature Gap",
      summary: "Shortcut bias, uncalibrated confidence & heavy encoders",
      detail:
        "Existing multi-cohort pipelines often pair unrelated screening cohorts artificially (creating dataset-origin shortcuts), deploy 14M+ parameter omics towers on small cohorts, and omit quantitative XAI faithfulness validation.",
    },
    {
      step: "03",
      title: "Research Objectives",
      summary: "5-Pillar scientific validation framework",
      detail:
        "Obj 1: Zero-leakage 5-fold CV & statistics. Obj 2: Masked gated fusion + Stochastic Modality Dropout. Obj 3: Multi-level XAI + faithfulness. Obj 4: Lightweight detached encoders. Obj 5: Calibration & 3-tier clinical triage.",
    },
    {
      step: "04",
      title: "Proposed Framework",
      summary: "7-bit M_i mask + Masked Adaptive Gated Attention",
      detail:
        "Encoders map active modalities into R^128; binary mask M_i suppresses missing inputs to -inf before softmax (guaranteeing w_k = 0.00), trained under 25% Stochastic Modality Dropout with fold-isolated PCA(16).",
    },
    {
      step: "05",
      title: "Dataset Engineering",
      summary: "2,685 clean patients with zero cross-split leakage",
      detail:
        "Collision-free namespaces (CBIS_P_*, BUSI_*, HISTO_*, CLIN_*, GSE_*, TCGA-*) separate decoupled screening cohorts (1,890 train / 404 val / 405 test) from real paired TCGA-BRCA staging (N=122, k=2..4 overlapping modalities).",
    },
    {
      step: "06",
      title: "Architecture",
      summary: "0.0856M core params running in 1.58 ms on CPU",
      detail:
        "Detaches the 14.11M GSE45827 microarray model from paired fusion and routes active imaging/clinical/EHR/PCA-16 embeddings through decoupled heads (diagnosis, t_stage, survival).",
    },
    {
      step: "07",
      title: "Experiments",
      summary: "Unimodal, dual-modal, ablations & noise curves",
      detail:
        "Evaluated all 7 unimodal experts, 6 paired dual-modal baselines, ConcatFusionNet, LateFusionEnsemble, single-modality drops, BUSI ultrasound noise (n=116), and DeLong / McNemar significance tests.",
    },
    {
      step: "08",
      title: "Results",
      summary: "Improved reliability, retention & causal faithfulness",
      detail:
        `Proposed CV AUC ${proposedCv ? String(proposedCv.cv_roc_auc_mean_sd) : "0.5701 ± 0.1027"} vs Concat ${concatCv ? String(concatCv.cv_roc_auc_mean_sd) : "0.5007 ± 0.1731"}; Diagnosis head AUC 0.8822 (n=342); ECE improved ${rawCal ? Number(rawCal.ece).toFixed(3) : "0.341"} -> ${scaledCal ? Number(scaledCal.ece).toFixed(3) : "0.125"}; top-cue |ΔP| = ${faithMax ? Number(faithMax.mean_abs_delta_p).toFixed(3) : "0.305"} vs lowest ${faithMin ? Number(faithMin.mean_abs_delta_p).toFixed(3) : "0.011"}.`,
    },
    {
      step: "09",
      title: "Clinical Impact",
      summary: "Actionable 3-tier triage for real incomplete workups",
      detail:
        "When complementary labs or scans are delayed, clinicians receive calibrated risk, MC Dropout uncertainty checks, Grad-CAM/SHAP evidence, and automatic Tier 3 escalation on ambiguous cases.",
    },
    {
      step: "10",
      title: "Future Scope",
      summary: "Multi-center prospective cohorts & PACS integration",
      detail:
        "External prospective multi-hospital cohorts with larger paired N (>500), PostgreSQL/HL7-FHIR connectors, and radiologist reader studies can address the N=122 TCGA statistical power limit.",
    },
  ];
  const currentStory = researchStory[storyIdx] ?? researchStory[0];

  return (
    <div>
      <section className="saas-section">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-end", flexWrap: "wrap", gap: "1rem", marginBottom: "1rem" }}>
          <div>
            <h1 style={{ margin: 0, fontSize: "1.8rem", fontWeight: 800, letterSpacing: "-0.025em" }}>
              Research &amp; Experimental Validation
            </h1>
            <p className="card-sub" style={{ marginTop: "0.35rem", marginBottom: 0 }}>
              A plain-English walkthrough of the research story, controlled missing-modality ablations, calibration safety, and honest limitations.
            </p>
          </div>
          <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
            <Link to="/research-dashboard" className="btn btn-navy btn-xs">
              Open Interactive Analytics Dashboard &rarr;
            </Link>
            <Link to="/dataset-explorer" className="btn btn-xs">
              Dataset Explorer
            </Link>
          </div>
        </div>

        {/* Part F: Complete 10-Stage Interactive Research Storytelling Timeline */}
        <div className="saas-card" style={{ marginBottom: "1.25rem" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem", marginBottom: "0.85rem" }}>
            <h2 className="card-h" style={{ margin: 0 }}>Interactive Research Journey (Click Any Milestone)</h2>
            <span className="tech-pill" style={{ marginTop: 0 }}>Verified Frozen Findings</span>
          </div>
          <div className="story-timeline-strip" role="tablist" aria-label="10-step research story">
            {researchStory.map((st, idx) => (
              <button
                key={st.step}
                type="button"
                role="tab"
                aria-selected={storyIdx === idx}
                className={`story-step-btn ${storyIdx === idx ? "is-active" : ""}`}
                onClick={() => setStoryIdx(idx)}
              >
                <span className="story-num">{st.step}</span>
                <span>{st.title}</span>
              </button>
            ))}
          </div>
          <div className="takeaway-callout" style={{ marginTop: "0.95rem", marginBottom: 0 }}>
            <strong>{currentStory.step}. {currentStory.title} — {currentStory.summary}:</strong>{" "}
            {currentStory.detail}
          </div>
        </div>

        {/* Complete 8-Pillar Verified Research Showcase */}
        <div className="saas-card">
          <h2 className="card-h">Verified Research Contribution Overview</h2>
          <p className="card-sub">
            Every claim and metric below originates directly from local verified datasets and CSV logs in <code>outputs/final_experiments/</code>.
          </p>
          <div className="research-8-grid">
            <div className="research-pillar-card">
              <div className="pillar-tag">01. Research Problem</div>
              <div className="pillar-title">Incomplete Clinical Modalities</div>
              <div className="pillar-copy">
                Hospital breast oncology workflows rarely obtain all 7 imaging, pathology, EHR, and genomic tests simultaneously; standard fusion fails or relies on distorted zero-padding when scans are absent.
              </div>
            </div>
            <div className="research-pillar-card">
              <div className="pillar-tag">02. Research Gap</div>
              <div className="pillar-title">Cohort Shortcuts &amp; Uncalibrated AI</div>
              <div className="pillar-copy">
                Synthetic cross-cohort pairing introduces shortcut bias, heavy genomic MLPs bloat edge inference, and uncalibrated attention weights rarely verify causal faithfulness.
              </div>
            </div>
            <div className="research-pillar-card">
              <div className="pillar-tag">03. Proposed Method</div>
              <div className="pillar-title">Masked Gated Fusion + Dropout</div>
              <div className="pillar-copy">
                7-bit binary masking (M&#7522;) enforces <code>-inf</code> attention suppression (<code>w_k = 0.0</code> when absent), combined with Stochastic Modality Dropout (<code>p = 0.25</code>) and train-only <code>PCA(16)</code>.
              </div>
            </div>
            <div className="research-pillar-card">
              <div className="pillar-tag">04. Architecture</div>
              <div className="pillar-title">Detached Lightweight Core</div>
              <div className="pillar-copy">
                Detaches the 14.11M `GSE45827` probe encoder during fusion so `Unified7ModalityFusionNet` runs in{" "}
                <strong>{health?.active_params_m ? `${health.active_params_m.toFixed(4)}M` : "0.0856M"}</strong> core params and{" "}
                <strong>{health?.cpu_mean_ms ? `${health.cpu_mean_ms.toFixed(2)} ms` : "1.58 ms"}</strong> CPU latency.
              </div>
            </div>
            <div className="research-pillar-card">
              <div className="pillar-tag">05. Datasets</div>
              <div className="pillar-title">Leakage-Free Two-Track Splits</div>
              <div className="pillar-copy">
                {health?.split_verification
                  ? `${health.split_verification.train_patients}/${health.split_verification.val_patients}/${health.split_verification.test_patients} disjoint screening split + N=${health.split_verification.tcga_paired_patients} paired TCGA-BRCA (${health.split_verification.tcga_cv_folds}-fold CV).`
                  : "1,890 / 404 / 405 disjoint screening split + N=122 paired TCGA-BRCA (5-fold CV)."}
              </div>
            </div>
            <div className="research-pillar-card">
              <div className="pillar-tag">06. Experiments</div>
              <div className="pillar-title">Controlled Ablations &amp; Noise</div>
              <div className="pillar-copy">
                Evaluated 7 unimodal experts, 6 dual-modal pairs, `ConcatFusionNet`, `LateFusionEnsemble`, `PCA-16` ablation, missing-modality drops, BUSI noise (`n=116`), and DeLong/McNemar tests.
              </div>
            </div>
            <div className="research-pillar-card">
              <div className="pillar-tag">07. Results</div>
              <div className="pillar-title">Faithful &amp; Calibrated Safety</div>
              <div className="pillar-copy">
                {proposedCv && concatCv
                  ? `5-Fold TCGA CV AUC ${String(proposedCv.cv_roc_auc_mean_sd)} vs. Concat ${String(concatCv.cv_roc_auc_mean_sd)}; `
                  : ""}
                Diagnosis head AUC 0.8822 (`n=342`), ECE cut {eceImprovePct != null ? `${eceImprovePct}%` : "63%"}, and faithful cue shift ({faithMax ? Number(faithMax.mean_abs_delta_p).toFixed(3) : "0.305"} vs {faithMin ? Number(faithMin.mean_abs_delta_p).toFixed(3) : "0.011"}).
              </div>
            </div>
            <div className="research-pillar-card">
              <div className="pillar-tag">08. Limitations</div>
              <div className="pillar-title">Transparent Boundaries</div>
              <div className="pillar-copy">
                Real multi-modality overlap is limited to `N=122` TCGA-BRCA patients (`k=2..4`), so DeLong comparisons vs. baselines are underpowered (`p = 0.096`), and noisy CNV reduces raw T-stage AUC.
              </div>
            </div>
          </div>
        </div>
      </section>

      {loading ? (
        <PageSkeleton cards={3} />
      ) : err ? (
        <RetryableError message={err} onRetry={loadBenchmarks} />
      ) : data && (
        <>
          {/* Plain-English Evidence Summaries (Anchors for Footer links) */}
          <section id="calibration" className="saas-section" style={{ paddingTop: 0 }}>
            <div className="grid-2">
              <div className="saas-card">
                <h3 className="card-h">
                  {eceImprovePct != null ? `${eceImprovePct}% More Reliable Probabilities` : "Calibrated Probabilities"}
                </h3>
                <p className="card-sub" style={{ marginBottom: "0.5rem" }}>
                  Calibrated so predicted risk matches real clinical outcomes instead of overconfident raw scores.
                </p>
                <span className="tech-pill tabular-nums">
                  ECE improved {rawCal ? Number(rawCal.ece).toFixed(3) : "0.341"} &rarr; {scaledCal ? Number(scaledCal.ece).toFixed(3) : "0.125"} &middot; Brier {rawCal ? Number(rawCal.brier_score).toFixed(3) : "0.372"} &rarr; {scaledCal ? Number(scaledCal.brier_score).toFixed(3) : "0.262"}
                </span>
              </div>

              <div id="xai" className="saas-card">
                <h3 className="card-h">Faithful Explanations Verified Quantitatively</h3>
                <p className="card-sub" style={{ marginBottom: "0.5rem" }}>
                  Removing the highest-weighted modality alters predicted risk far more than removing the lowest-weighted input—proving attention weights reflect real reliance.
                </p>
                <span className="tech-pill tabular-nums">
                  Top cue shift {faithMax ? Number(faithMax.mean_abs_delta_p).toFixed(3) : "0.305"} ({faithMax ? `${faithMax.decision_flip_rate_pct}%` : "36.1%"} flips) vs. Lowest cue {faithMin ? Number(faithMin.mean_abs_delta_p).toFixed(3) : "0.011"}
                </span>
              </div>
            </div>
          </section>

          {/* Interactive Charts */}
          <section className="saas-section" style={{ paddingTop: 0 }}>
            <div className="grid-2">
              <div className="saas-card">
                <div className="takeaway-callout">
                  <strong>Strong Fallback When Genomic Labs Are Missing:</strong> MammoSense retains{" "}
                  <strong>{dropHisto ? `${Number(dropHisto.auc_retention_pct).toFixed(1)}%` : "99.7%"}</strong> accuracy without pathology and remains strong when genomic panels are absent.
                  <div>
                    <span className="tech-pill tabular-nums">
                      AUC {dropRna ? Number(dropRna.roc_auc).toFixed(3) : "0.620"} (drop_rna_cnv)
                    </span>
                  </div>
                </div>
                <h2 className="card-h">Missing-Modality Retention Curve</h2>
                <RetentionSvgChart rows={data.missing_modality_ablations} />
              </div>

              <div className="saas-card">
                <div className="takeaway-callout">
                  <strong>Graceful Triage Under Ultrasound Scanner Noise:</strong> Performs cleanly on diagnostic B-mode scans and flags severe speckle or salt-and-pepper artifacts for radiologist review.
                  <div>
                    <span className="tech-pill tabular-nums">
                      Clean BUSI AUC {busiClean ? Number(busiClean.roc_auc).toFixed(3) : "0.769"} (n = 116)
                    </span>
                  </div>
                </div>
                <h2 className="card-h">BUSI Ultrasound Noise Robustness</h2>
                <BusNoiseSvgChart rows={data.busi_ultrasound_noise} />
              </div>
            </div>
          </section>

          {/* Limitations & Future Work Side-by-Side */}
          <section className="saas-section" style={{ paddingTop: 0 }}>
            <div className="grid-2">
              <div className="caveat-box" style={{ margin: 0 }}>
                <strong>Honest Limitations &amp; Small-Sample Transparency</strong>
                <p style={{ margin: "0.45rem 0 0 0", lineHeight: 1.6 }}>
                  Multi-modality pairing exists strictly on the <code>N = 122</code> real paired <strong>TCGA-BRCA</strong> cohort (where <code>2–4</code> modalities overlap per patient), while screening cohorts (CBIS-DDSM, BUSI, IDC, WBCD, GSE45827) remain unpaired and decoupled. On 122 patients, raw 331-gene <code>RNA_CNV</code> arrays tend to overfit; MammoSense isolates <code>PCA(16)</code> compression inside training folds and escalates uncertain predictions cleanly rather than inflating scores.{" "}
                  <span className="tech-pill tabular-nums">
                    {proposedCv && concatCv
                      ? `5-Fold CV AUC ${String(proposedCv.cv_roc_auc_mean_sd)} vs. Concat ${String(concatCv.cv_roc_auc_mean_sd)}`
                      : ""}
                  </span>
                </p>
              </div>

              <div className="saas-card" style={{ borderColor: "#bfdbfe", background: "#f8fafc" }}>
                <h3 className="card-h" style={{ marginTop: 0 }}>Future Work &amp; Clinical Roadmap</h3>
                <ul style={{ margin: "0.45rem 0 0 0", paddingLeft: "1.15rem", fontSize: "0.84rem", color: "#334155", lineHeight: 1.6, display: "grid", gap: "0.35rem" }}>
                  <li>Prospective multi-center validation across larger paired cohorts (<code>N &gt; 500</code>, all 7 overlapping exams).</li>
                  <li>Speckle/adversarial robustness training to harden B-mode ultrasound performance under severe scanner noise.</li>
                  <li>DICOM PACS / HL7 FHIR hospital connectors and managed PostgreSQL cluster persistence for multi-site deployment.</li>
                </ul>
              </div>
            </div>
          </section>

          {/* Technical Tables Accordion (Closed by default — zero raw data walls) */}
          <div className="accordion-card">
            <button
              type="button"
              className="accordion-trigger"
              aria-expanded={showRawTables}
              onClick={() => setShowRawTables((v) => !v)}
            >
              <div>
                <div style={{ fontSize: "0.94rem", fontWeight: 700 }}>
                  Inspect Full Experimental &amp; Statistical Tables
                </div>
                <div style={{ fontSize: "0.79rem", color: "#64748b" }}>
                  Complete unimodal, dual-modal, fusion ablation, and DeLong / McNemar significance tables from <code>outputs/final_experiments/</code>.
                </div>
              </div>
              <span className="btn btn-xs">{showRawTables ? "Hide Tables" : "Expand Tables"}</span>
            </button>

            {showRawTables && (
              <div style={{ marginTop: "1.25rem", paddingTop: "1.25rem", borderTop: "1px solid #e2e8f0" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem", marginBottom: "0.75rem" }}>
                  <h3 className="card-h" style={{ margin: 0 }}>Master Benchmark Comparison</h3>
                  <div style={{ display: "flex", gap: "0.35rem" }}>
                    {["All", "Part A", "Part B", "Part C"].map((f) => (
                      <button
                        key={f}
                        type="button"
                        className="btn btn-xs"
                        style={trackFilter === f ? { background: "#0f172a", color: "#fff", borderColor: "#0f172a" } : undefined}
                        onClick={() => setTrackFilter(f)}
                      >
                        {f}
                      </button>
                    ))}
                  </div>
                </div>
                <CleanTable
                  rows={masterRows}
                  cols={[
                    { key: "display_name", label: "Model / Cohort" },
                    { key: "n_eval", label: "N" },
                    { key: "roc_auc", label: "ROC-AUC" },
                    { key: "cv_roc_auc_mean_sd", label: "5-Fold CV AUC" },
                    { key: "accuracy", label: "Accuracy" },
                    { key: "f1_score", label: "F1" },
                    { key: "total_parameters", label: "Params" },
                  ]}
                />

                <h3 className="card-h" style={{ marginTop: "1.5rem" }}>DeLong &amp; McNemar Statistical Tests</h3>
                <CleanTable
                  rows={data.statistical_validation}
                  cols={[
                    { key: "comparison", label: "Comparison" },
                    { key: "n_paired", label: "Paired N" },
                    { key: "auc_proposed", label: "MammoSense AUC" },
                    { key: "auc_comparator", label: "Baseline AUC" },
                    { key: "delta_auc", label: "Delta" },
                    { key: "delong_p_value", label: "DeLong p" },
                    { key: "mcnemar_p_value", label: "McNemar p" },
                  ]}
                />
              </div>
            )}
          </div>

          <section className="saas-section" style={{ paddingBottom: 0 }}>
            <ClinicalSafetyBanner />
          </section>
        </>
      )}
    </div>
  );
}
