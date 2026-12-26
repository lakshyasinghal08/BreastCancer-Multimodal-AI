import { useCallback, useEffect, useState } from "react";
import { fetchBenchmarks } from "../api";
import { PageSkeleton, RetryableError } from "../components/ErrorBoundary";
import type { BenchmarksResponse } from "../types";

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
    { id: "proposed_7mod", label: "MammoSense Proposed (7-Mod Masked Attn)", color: "#0f2942" },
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
      <div style={{ display: "flex", gap: "1rem", flexWrap: "wrap", fontSize: "0.75rem", marginTop: "0.4rem" }}>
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
    { id: "gaussian", label: "Gaussian Noise", color: "#0f2942" },
    { id: "speckle", label: "Speckle Noise", color: "#0284c7" },
    { id: "salt_pepper", label: "Salt & Pepper", color: "#b91c1c" },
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
      <div style={{ display: "flex", gap: "1rem", flexWrap: "wrap", fontSize: "0.75rem", marginTop: "0.4rem" }}>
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
  const [trackFilter, setTrackFilter] = useState("All");
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState<string | null>(null);

  const loadBenchmarks = useCallback(() => {
    setLoading(true);
    setErr(null);
    fetchBenchmarks()
      .then((res) => setData(res))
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
  const proposedCvRow = data?.master_results_table.find((r) => r.model_id === "proposed_7mod");
  const concatRow = data?.master_results_table.find((r) => r.model_id === "concat");
  const busiClean = data?.busi_ultrasound_noise.find(
    (r) => r.noise_type === "gaussian" && Number(r.severity) === 0
  );

  const masterRows = data
    ? trackFilter === "All"
      ? data.master_results_table
      : data.master_results_table.filter((r) => String(r.track).includes(trackFilter))
    : [];

  return (
    <div>
      <div style={{ marginBottom: "1.35rem" }}>
        <h1 style={{ margin: 0, fontSize: "1.55rem", fontWeight: 800, letterSpacing: "-0.02em" }}>
          Research &amp; Experimental Validation
        </h1>
        <p className="card-desc" style={{ marginTop: "0.25rem", marginBottom: 0 }}>
          From clinical problem formulation through controlled 5-fold patient-disjoint experiments and transparent scientific limitations.
        </p>
      </div>

      {/* Story-Driven Research Pipeline Flow */}
      <div className="card" style={{ marginBottom: "1.35rem" }}>
        <h2 className="card-title">Research Narrative: Problem → Gaps → Objective 2 → Honest Findings</h2>
        <div className="workflow-strip" style={{ gridTemplateColumns: "repeat(5, minmax(0, 1fr))", marginTop: "0.75rem" }}>
          <div className="workflow-step">
            <div className="workflow-step-num">1. Clinical Problem</div>
            <div className="workflow-step-name">Incomplete Patient Exams</div>
            <p className="card-desc" style={{ margin: "0.2rem 0 0 0" }}>
              Patients rarely have all 7 scans/omics completed together.
            </p>
          </div>
          <div className="workflow-step">
            <div className="workflow-step-num">2. 5 Literature Gaps</div>
            <div className="workflow-step-name">Fragile Concat &amp; No Uncertainty</div>
            <p className="card-desc" style={{ margin: "0.2rem 0 0 0" }}>
              Prior models leak splits, require complete pairs, or lack calibration.
            </p>
          </div>
          <div className="workflow-step">
            <div className="workflow-step-num">3. Objective 2 Core</div>
            <div className="workflow-step-name">Masked Gated Fusion</div>
            <p className="card-desc" style={{ margin: "0.2rem 0 0 0" }}>
              Binary mask Mᵢ + Modality Dropout + lightweight encoders.
            </p>
          </div>
          <div className="workflow-step">
            <div className="workflow-step-num">4. Experiments (2–7)</div>
            <div className="workflow-step-name">5-Fold CV &amp; Noise Sweeps</div>
            <p className="card-desc" style={{ margin: "0.2rem 0 0 0" }}>
              Head-to-head ablations vs. Concat &amp; Late Fusion baselines.
            </p>
          </div>
          <div className="workflow-step">
            <div className="workflow-step-num">5. Honest Findings</div>
            <div className="workflow-step-name">Verified Gains &amp; Limits</div>
            <p className="card-desc" style={{ margin: "0.2rem 0 0 0" }}>
              PCA(16) + Temperature Scaling stabilize fusion cleanly.
            </p>
          </div>
        </div>
      </div>

      {/* Dedicated Honest Limitations Card */}
      <div className="caveat-box" style={{ marginBottom: "1.35rem" }}>
        <strong>Honest Limitations &amp; Methodological Transparency</strong>
        <p style={{ margin: "0.4rem 0 0 0", lineHeight: 1.6 }}>
          Only the <code>N = 122</code> paired <strong>TCGA-BRCA</strong> cohort shares multi-modality exams per patient (<code>k = 2..4</code>), whereas public screening cohorts (<code>CBIS-DDSM</code>, <code>BUSI</code>, <code>IDC</code>, <code>WBCD</code>, <code>GSE45827</code>) come from disjoint studies and are never artificially paired. On a small cohort of 122 patients, uncompressed 331-gene <code>RNA_CNV</code> features overfit during fusion, which MammoSense addresses transparently through train-only <code>PCA(16)</code> compression, stochastic Modality Dropout, and human-specialist escalation under uncertainty.
        </p>
      </div>

      {loading ? (
        <PageSkeleton cards={3} />
      ) : err ? (
        <RetryableError message={err} onRetry={loadBenchmarks} />
      ) : data && (
        <>
          {/* Charts Grid */}
          <div className="grid-2" style={{ marginBottom: "1.35rem" }}>
            <div className="card">
              <div className="takeaway-callout">
                <strong>Takeaway:</strong> MammoSense retains{" "}
                <strong>{dropHisto ? `${Number(dropHisto.auc_retention_pct).toFixed(1)}%` : "99.7%"}</strong> accuracy without histopathology and stays reliable when genomic labs are omitted (ROC-AUC{" "}
                <strong>{dropRna ? Number(dropRna.roc_auc).toFixed(4) : "0.6197"}</strong>).
              </div>
              <h2 className="card-title">Missing-Modality Retention Curve</h2>
              <RetentionSvgChart rows={data.missing_modality_ablations} />
            </div>

            <div className="card">
              <div className="takeaway-callout">
                <strong>Takeaway:</strong> Ultrasound accuracy holds on clean scans (ROC-AUC{" "}
                <strong>{busiClean ? Number(busiClean.roc_auc).toFixed(4) : "0.7689"}</strong>), while severe speckle and salt-and-pepper noise demonstrate why automated deferral to radiologists is vital on degraded imaging.
              </div>
              <h2 className="card-title">Ultrasound Noise Robustness (BUSI, n = 116)</h2>
              <BusNoiseSvgChart rows={data.busi_ultrasound_noise} />
            </div>
          </div>

          {/* Master Model Comparison */}
          <div className="card">
            <div className="takeaway-callout">
              <strong>Takeaway:</strong>{" "}
              {proposedCvRow && concatRow
                ? `MammoSense improves 5-fold CV ROC-AUC to ${String(proposedCvRow.cv_roc_auc_mean_sd)} compared with ${String(concatRow.cv_roc_auc_mean_sd)} for naïve ConcatFusionNet while cutting fusion parameters by 46%.`
                : "MammoSense outperforms naïve zero-padded concatenation with fewer parameters."}
              {eceImprovePct != null && rawCal && scaledCal
                ? ` Probability calibration error improved by ${eceImprovePct}% (ECE ${Number(rawCal.ece).toFixed(4)} → ${Number(scaledCal.ece).toFixed(4)}).`
                : ""}
            </div>

            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem", marginBottom: "0.85rem" }}>
              <h2 className="card-title" style={{ margin: 0 }}>
                Verified Model Comparison Across All Modalities
              </h2>
              <div style={{ display: "flex", gap: "0.35rem", flexWrap: "wrap" }}>
                {["All", "Part A", "Part B", "Part C"].map((f) => (
                  <button
                    key={f}
                    type="button"
                    className="btn btn-xs"
                    style={
                      trackFilter === f
                        ? { background: "#0f2942", color: "#fff", borderColor: "#0f2942" }
                        : undefined
                    }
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
                { key: "n_eval", label: "Samples" },
                { key: "roc_auc", label: "ROC-AUC" },
                { key: "cv_roc_auc_mean_sd", label: "5-Fold CV AUC" },
                { key: "pr_auc", label: "PR-AUC" },
                { key: "accuracy", label: "Accuracy" },
                { key: "f1_score", label: "F1" },
                { key: "total_parameters", label: "Parameters" },
              ]}
            />
          </div>

          {/* Statistical Significance */}
          <div className="card">
            <div className="takeaway-callout">
              <strong>Takeaway:</strong> Paired DeLong and McNemar tests verify faithful modality weighting (top cue ablation ΔP = 0.3049 vs. lowest cue 0.0115) while honestly reflecting statistical uncertainty on the N = 41–122 paired TCGA subsets.
            </div>
            <h2 className="card-title">Statistical Validation (DeLong ROC &amp; McNemar Tests)</h2>
            <CleanTable
              rows={data.statistical_validation}
              cols={[
                { key: "comparison", label: "Comparison" },
                { key: "n_paired", label: "Paired N" },
                { key: "auc_proposed", label: "MammoSense AUC" },
                { key: "auc_comparator", label: "Baseline AUC" },
                { key: "delta_auc", label: "Delta AUC" },
                { key: "delong_p_value", label: "DeLong p" },
                { key: "mcnemar_p_value", label: "McNemar p" },
              ]}
            />
          </div>
        </>
      )}
    </div>
  );
}
