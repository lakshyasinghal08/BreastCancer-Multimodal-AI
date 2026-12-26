import { useRef, useState } from "react";
import { base64ToFile, fetchPreset, runPrediction } from "../api";
import { PageSkeleton } from "../components/ErrorBoundary";
import type { PredictResponse, TaskType } from "../types";

type ImageKey = "mammography" | "ultrasound" | "histopathology" | "mri";
type TabularKey = "clinical" | "ehr" | "rna_cnv";

const IMAGE_SLOTS: Array<{ key: ImageKey; title: string; subtitle: string }> = [
  { key: "mammography", title: "Mammography", subtitle: "CBIS-DDSM scan (.png/.jpg)" },
  { key: "ultrasound", title: "Ultrasound", subtitle: "BUSI B-mode (.png/.jpg)" },
  { key: "histopathology", title: "Histopathology", subtitle: "IDC / SVS tile (.png/.jpg)" },
  { key: "mri", title: "Breast MRI", subtitle: "TCGA DCE slice (.png/.jpg)" },
];

function ImageDropCard({
  label,
  subtitle,
  file,
  onSelect,
}: {
  label: string;
  subtitle: string;
  file: File | null | undefined;
  onSelect: (f: File | null) => void;
}) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);

  return (
    <div
      role="button"
      tabIndex={0}
      className={`dropzone-card ${dragging ? "dragging" : ""} ${file ? "populated" : ""}`}
      onClick={() => inputRef.current?.click()}
      onKeyDown={(e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          inputRef.current?.click();
        }
      }}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        const f = e.dataTransfer.files?.[0];
        if (f) onSelect(f);
      }}
    >
      <input
        ref={inputRef}
        type="file"
        accept="image/png,image/jpeg"
        style={{ display: "none" }}
        onChange={(e) => onSelect(e.target.files?.[0] ?? null)}
      />
      <div className="dropzone-top">
        <span>{label}</span>
        {file && (
          <button
            type="button"
            className="btn btn-xs"
            onClick={(e) => {
              e.stopPropagation();
              onSelect(null);
            }}
          >
            Omit
          </button>
        )}
      </div>
      <div className="dropzone-meta" style={file ? { color: "#0f2942", fontWeight: 600 } : undefined}>
        {file ? `${file.name} (${(file.size / 1024).toFixed(1)} KB)` : subtitle}
      </div>
    </div>
  );
}

function TabularDropField({
  id,
  label,
  placeholder,
  value,
  onChange,
}: {
  id: string;
  label: string;
  placeholder: string;
  value: string;
  onChange: (val: string) => void;
}) {
  const fileRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);

  const readFileText = (f: File) => {
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === "string") onChange(reader.result);
    };
    reader.readAsText(f);
  };

  return (
    <div
      style={{ marginBottom: "0.75rem" }}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragging(false);
        const f = e.dataTransfer.files?.[0];
        if (f) readFileText(f);
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.28rem" }}>
        <label htmlFor={id} style={{ fontSize: "0.79rem", fontWeight: 600 }}>
          {label}
        </label>
        <div style={{ display: "flex", gap: "0.3rem" }}>
          <input
            ref={fileRef}
            type="file"
            accept=".csv,.json,text/csv,application/json"
            style={{ display: "none" }}
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) readFileText(f);
            }}
          />
          <button type="button" className="btn btn-xs" onClick={() => fileRef.current?.click()}>
            Upload CSV
          </button>
          {value && (
            <button type="button" className="btn btn-xs" onClick={() => onChange("")}>
              Omit
            </button>
          )}
        </div>
      </div>
      <textarea
        id={id}
        className="textarea-field"
        style={dragging ? { borderColor: "#0f2942", background: "#eff6ff" } : undefined}
        placeholder={placeholder}
        value={value}
        onChange={(e) => onChange(e.target.value)}
      />
    </div>
  );
}

export function AnalyzePage() {
  const [taskType, setTaskType] = useState<TaskType>("t_stage");
  const [imageFiles, setImageFiles] = useState<Partial<Record<ImageKey, File | null>>>({});
  const [tabular, setTabular] = useState<Record<TabularKey, string>>({
    clinical: "",
    ehr: "",
    rna_cnv: "",
  });

  const [presetInfo, setPresetInfo] = useState<{
    title: string;
    patientId: string;
    groundTruth: string;
  } | null>(null);
  const [loadingPreset, setLoadingPreset] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [showTechnical, setShowTechnical] = useState(false);

  const handleLoadPreset = async (presetId: string) => {
    setErrorMsg(null);
    setLoadingPreset(true);
    try {
      const preset = await fetchPreset(presetId);
      const nextImgs: Partial<Record<ImageKey, File | null>> = {};
      for (const im of preset.images) {
        nextImgs[im.modality_key as ImageKey] = base64ToFile(
          im.base64_data,
          im.filename,
          im.content_type
        );
      }
      const nextTab: Record<TabularKey, string> = {
        clinical: preset.clinical_data ? JSON.stringify(preset.clinical_data) : "",
        ehr: preset.ehr_data ? JSON.stringify(preset.ehr_data) : "",
        rna_cnv: preset.rna_cnv_data ? JSON.stringify(preset.rna_cnv_data) : "",
      };
      setTaskType(preset.task_type);
      setImageFiles(nextImgs);
      setTabular(nextTab);
      setPresetInfo({
        title: preset.title,
        patientId: preset.patient_id,
        groundTruth: preset.ground_truth_label,
      });

      setSubmitting(true);
      const pred = await runPrediction({
        taskType: preset.task_type,
        imageFiles: nextImgs,
        clinicalText: nextTab.clinical,
        ehrText: nextTab.ehr,
        rnaCnvText: nextTab.rna_cnv,
      });
      setResult(pred);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load sample record.");
    } finally {
      setLoadingPreset(false);
      setSubmitting(false);
    }
  };

  const handleAnalyze = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    setSubmitting(true);
    try {
      const pred = await runPrediction({
        taskType,
        imageFiles,
        clinicalText: tabular.clinical,
        ehrText: tabular.ehr,
        rnaCnvText: tabular.rna_cnv,
      });
      setResult(pred);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Inference failed.");
    } finally {
      setSubmitting(false);
    }
  };

  const buildRedactedJson = (res: PredictResponse) => ({
    ...res,
    gradcam_overlays: res.gradcam_overlays.map((g) => ({
      modality_key: g.modality_key,
      predicted_modality_prob: g.predicted_modality_prob,
      target_class_index: g.target_class_index,
      base64_preview: `${g.gradcam_overlay_base64.slice(0, 28)}...(len=${g.gradcam_overlay_base64.length})`,
    })),
  });

  return (
    <div>
      <div style={{ marginBottom: "1.35rem" }}>
        <h1 style={{ margin: 0, fontSize: "1.55rem", fontWeight: 800, letterSpacing: "-0.02em" }}>
          Analyze Patient Case
        </h1>
        <p className="card-desc" style={{ marginTop: "0.25rem", marginBottom: 0 }}>
          Upload any subset of scans or lab records, or click a quick-load anonymized test sample to run MammoSense live.
        </p>
      </div>

      <div className="analyze-grid">
        {/* Left Acquisition Workspace */}
        <aside className="card" aria-label="Patient Modality Inputs">
          <h2 className="card-title">Quick-Load Real Sample</h2>
          <p className="card-desc">
            Pulled directly from held-out local test splits so evaluators can test complete vs. incomplete cases immediately.
          </p>
          <div style={{ display: "flex", flexDirection: "column", gap: "0.45rem" }}>
            <button
              type="button"
              className="btn"
              disabled={loadingPreset || submitting}
              onClick={() => void handleLoadPreset("tcga_complete")}
            >
              Sample A: Complete Record (4 Modalities)
            </button>
            <button
              type="button"
              className="btn"
              disabled={loadingPreset || submitting}
              onClick={() => void handleLoadPreset("tcga_missing")}
            >
              Sample B: Missing MRI &amp; Lab Report
            </button>
            <button
              type="button"
              className="btn"
              disabled={loadingPreset || submitting}
              onClick={() => void handleLoadPreset("screening_multimodal")}
            >
              Sample C: Screening Exam (Mammo + US + FNA)
            </button>
          </div>

          {presetInfo && (
            <div
              style={{
                marginTop: "0.85rem",
                padding: "0.65rem 0.78rem",
                background: "#f8fafc",
                border: "1px solid #e2e8f0",
                borderRadius: "8px",
                fontSize: "0.78rem",
              }}
            >
              <div><strong>Anonymized ID:</strong> {presetInfo.patientId}</div>
              <div><strong>Held-Out Reference:</strong> {presetInfo.groundTruth}</div>
            </div>
          )}

          <form onSubmit={(e) => void handleAnalyze(e)}>
            <div className="section-overline">Clinical Assessment Goal</div>
            <select
              className="select-field"
              aria-label="Clinical Assessment Goal"
              value={taskType}
              onChange={(e) => setTaskType(e.target.value as TaskType)}
            >
              <option value="diagnosis">Lesion Malignancy Assessment (Benign vs. Malignant)</option>
              <option value="t_stage">Tumor Stage Stratification (Early T1 vs. T2+)</option>
              <option value="survival">Follow-Up Risk Trajectory (EHR Survival)</option>
            </select>

            <div className="section-overline">Imaging Scans (Drag &amp; Drop Any Subset)</div>
            <div className="dropzone-grid">
              {IMAGE_SLOTS.map((slot) => (
                <ImageDropCard
                  key={slot.key}
                  label={slot.title}
                  subtitle={slot.subtitle}
                  file={imageFiles[slot.key]}
                  onSelect={(f) => setImageFiles((prev) => ({ ...prev, [slot.key]: f }))}
                />
              ))}
            </div>

            <div className="section-overline">Clinical &amp; Genomic CSVs (Optional)</div>
            <TabularDropField
              id="clin-csv"
              label="Clinical Biomarkers (WBCD CSV)"
              placeholder='Drop .csv/.json or paste row: {"radius_mean": 17.99, ...}'
              value={tabular.clinical}
              onChange={(val) => setTabular((prev) => ({ ...prev, clinical: val }))}
            />
            <TabularDropField
              id="ehr-csv"
              label="EHR Record (BRCA CSV)"
              placeholder='Drop .csv/.json or paste row: {"Age": 54, "ER status": "Positive", ...}'
              value={tabular.ehr}
              onChange={(val) => setTabular((prev) => ({ ...prev, ehr: val }))}
            />
            <TabularDropField
              id="rna-csv"
              label="Genomic Expression (RNA_CNV CSV)"
              placeholder="Drop .csv/.json or paste 331 RNA_CNV genes / 16 PCA coords"
              value={tabular.rna_cnv}
              onChange={(val) => setTabular((prev) => ({ ...prev, rna_cnv: val }))}
            />

            <button
              type="submit"
              className="btn btn-navy"
              style={{ width: "100%", padding: "0.78rem 1rem", marginTop: "0.45rem" }}
              disabled={submitting || loadingPreset}
            >
              {submitting && <span className="spinner" aria-hidden="true" />}
              {submitting ? "Evaluating Patient Inputs..." : "Run Analysis"}
            </button>
          </form>
        </aside>

        {/* Right Result Column */}
        <section aria-label="Plain-English Decision Output">
          {errorMsg && (
            <div className="error-panel" role="alert">
              <div>
                <strong>Analysis Alert:</strong> {errorMsg}
              </div>
              <button
                type="button"
                className="btn btn-xs"
                onClick={() => setErrorMsg(null)}
              >
                Dismiss
              </button>
            </div>
          )}

          {submitting && !result ? (
            <PageSkeleton cards={3} />
          ) : !result ? (
            <div className="card" style={{ padding: "3rem 2rem", textAlign: "center" }}>
              <h2 className="card-title" style={{ fontSize: "1.18rem" }}>
                Ready for Multimodal Case Evaluation
              </h2>
              <p className="card-desc" style={{ maxWidth: "520px", margin: "0.55rem auto 1.25rem auto" }}>
                Select <strong>Sample A (Complete Record)</strong> or <strong>Sample B (Missing MRI &amp; Lab Report)</strong> on the left to observe live PyTorch risk scoring, safe missing-modality gating, and visual explanations.
              </p>
            </div>
          ) : (
            <>
              {/* 1. Primary Decision & Triage Action */}
              <div className={`decision-hero ${result.triage_code}`} role="status">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "1rem", flexWrap: "wrap" }}>
                  <div style={{ maxWidth: "520px" }}>
                    <span className={`triage-badge ${result.triage_code}`}>
                      {result.triage_action_headline}
                    </span>
                    <h2 style={{ margin: "0.75rem 0 0.25rem 0", fontSize: "1.32rem", fontWeight: 700 }}>
                      {result.triage_risk_band}
                    </h2>
                    <p style={{ margin: 0, fontSize: "0.88rem", color: "#334155" }}>
                      {result.triage_rationale}
                    </p>
                  </div>

                  <div style={{ textAlign: "right" }}>
                    <div className="metric-label">Calibrated Likelihood</div>
                    <div className="tabular-nums" style={{ fontSize: "2.25rem", fontWeight: 800, letterSpacing: "-0.03em", lineHeight: 1.1 }}>
                      {(result.calibrated_probability * 100).toFixed(1)}%
                    </div>
                    <div className="metric-sub">{result.predicted_class}</div>
                  </div>
                </div>

                {/* 2. Model Confidence & Operational Summary */}
                <div className="hero-metrics">
                  <div>
                    <div className="metric-label">Model Confidence</div>
                    <div className="metric-val">{result.confidence_headline}</div>
                    <div className="metric-sub tabular-nums">
                      Disagreement &sigma; = {result.mc_std.toFixed(3)}
                    </div>
                  </div>
                  <div>
                    <div className="metric-label">Recommended Next Step</div>
                    <div style={{ fontSize: "0.84rem", fontWeight: 600, color: "#0f172a", marginTop: "0.18rem" }}>
                      {result.recommended_next_step}
                    </div>
                  </div>
                  <div>
                    <div className="metric-label">Inputs &amp; Runtime</div>
                    <div className="metric-val tabular-nums">
                      {result.active_modality_count} of 7 Active ({result.inference_latency_ms.toFixed(0)} ms)
                    </div>
                    <div className="metric-sub">
                      {7 - result.active_modality_count} missing source(s) safely ignored
                    </div>
                  </div>
                </div>
              </div>

              {/* 3. Active vs. Safely Ignored Inputs */}
              <div className="card">
                <h3 className="card-title">Active vs. Safely Ignored Inputs</h3>
                <p className="card-desc">
                  Each modality shows its actual influence on this assessment. Unavailable tests are masked out and strictly assigned <strong>0% influence</strong>.
                </p>
                {result.modality_breakdown.map((m) => (
                  <div className="gate-row" key={m.modality_key}>
                    <div style={{ fontWeight: m.present ? 700 : 400, color: m.present ? "#0f172a" : "#64748b" }}>
                      {m.display_name}
                    </div>
                    <div>
                      <span className={`gate-chip ${m.present ? "provided" : "missing"}`}>
                        {m.present ? "Provided" : "Missing"}
                      </span>
                    </div>
                    <div className="weight-track" aria-hidden="true">
                      <div
                        className="weight-fill"
                        style={{ width: `${Math.min(100, m.influence_pct)}%` }}
                      />
                    </div>
                    <div
                      className="tabular-nums"
                      style={{
                        textAlign: "right",
                        fontSize: "0.76rem",
                        fontWeight: m.present ? 700 : 500,
                        color: m.present ? "#0f2942" : "#64748b",
                        whiteSpace: "nowrap",
                      }}
                    >
                      {m.present ? `${m.influence_pct.toFixed(1)}% influence` : "0% (Ignored)"}
                    </div>
                  </div>
                ))}
              </div>

              {/* 4. Visual Evidence (Grad-CAM & SHAP) */}
              <div className="card">
                <h3 className="card-title">Visual &amp; Feature Evidence</h3>
                <p className="card-desc">
                  Heatmaps highlight the tissue regions most scrutinized by the imaging model; bar charts show which lab markers raised or lowered predicted risk.
                </p>

                {result.gradcam_overlays.map((gc) => (
                  <div className="gradcam-card" key={gc.modality_key}>
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.84rem", fontWeight: 700 }}>
                      <span>{gc.display_name} — Attention Focus</span>
                      <span className="tabular-nums" style={{ color: "#475569" }}>
                        Scan-alone score: {(gc.predicted_modality_prob * 100).toFixed(0)}%
                      </span>
                    </div>
                    <div className="gradcam-triptych">
                      <figure>
                        <img
                          src={`data:image/png;base64,${gc.original_image_base64}`}
                          alt={`${gc.display_name} input`}
                        />
                        <figcaption>Original Scan</figcaption>
                      </figure>
                      <figure>
                        <img
                          src={`data:image/png;base64,${gc.gradcam_overlay_base64}`}
                          alt={`${gc.display_name} Grad-CAM heatmap`}
                        />
                        <figcaption>Primary Focus (Grad-CAM)</figcaption>
                      </figure>
                      <figure>
                        <img
                          src={`data:image/png;base64,${gc.gradcam_pp_overlay_base64}`}
                          alt={`${gc.display_name} Grad-CAM++ heatmap`}
                        />
                        <figcaption>Fine Localization (Grad-CAM++)</figcaption>
                      </figure>
                    </div>
                  </div>
                ))}

                {result.tabular_attributions.map((bundle) => {
                  const maxAbs = Math.max(
                    ...bundle.top_features.map((f) => f.abs_shap_value),
                    1e-6
                  );
                  return (
                    <div className="gradcam-card" key={bundle.modality_key}>
                      <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.84rem", fontWeight: 700, marginBottom: "0.55rem" }}>
                        <span>{bundle.display_name} — Top Drivers (SHAP)</span>
                        <span style={{ fontSize: "0.73rem", color: "#64748b", fontWeight: 500 }}>
                          Red: raises risk &middot; Blue: lowers risk
                        </span>
                      </div>
                      {bundle.top_features.map((feat) => (
                        <div className="shap-row" key={feat.feature_name}>
                          <div className="shap-name" title={`${feat.feature_name} = ${feat.feature_value}`}>
                            {feat.feature_name}
                          </div>
                          <div className="shap-track">
                            <div
                              className={feat.shap_value >= 0 ? "shap-pos" : "shap-neg"}
                              style={{ width: `${Math.min(100, (feat.abs_shap_value / maxAbs) * 100)}%` }}
                            />
                          </div>
                          <div className="tabular-nums" style={{ textAlign: "right", fontWeight: 600 }}>
                            {feat.shap_value >= 0 ? "Raises +" : "Lowers "}
                            {Math.abs(feat.shap_value).toFixed(3)}
                          </div>
                        </div>
                      ))}
                    </div>
                  );
                })}
              </div>

              {/* 5. Collapsible Technical Details Toggle (OFF by default) */}
              <div className="tech-drawer">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "1rem", flexWrap: "wrap" }}>
                  <div>
                    <div style={{ fontSize: "0.88rem", fontWeight: 700 }}>
                      Technical Details &amp; Raw API Output
                    </div>
                    <div style={{ fontSize: "0.76rem", color: "#64748b" }}>
                      Inspect raw logits, Temperature Scaling (T), binary mask Mᵢ, MC variance, and JSON payload.
                    </div>
                  </div>
                  <button
                    type="button"
                    className="btn"
                    aria-expanded={showTechnical}
                    onClick={() => setShowTechnical((v) => !v)}
                  >
                    {showTechnical ? "Hide Technical Details" : "Show Technical Details"}
                  </button>
                </div>

                {showTechnical && (
                  <div style={{ marginTop: "1rem", paddingTop: "1rem", borderTop: "1px solid #e2e8f0" }}>
                    <div className="hero-metrics" style={{ marginTop: 0, paddingTop: 0, borderTop: "none", marginBottom: "1rem" }}>
                      <div>
                        <div className="metric-label">Raw Logits</div>
                        <div className="metric-val tabular-nums">
                          [{result.raw_logits[0]}, {result.raw_logits[1]}]
                        </div>
                      </div>
                      <div>
                        <div className="metric-label">Temp &amp; MC Std</div>
                        <div className="metric-val tabular-nums">
                          T = {result.temperature_used.toFixed(4)} / &sigma; = {result.mc_std.toFixed(4)}
                        </div>
                      </div>
                      <div>
                        <div className="metric-label">Binary Mask Mᵢ</div>
                        <div className="metric-val tabular-nums">
                          [{result.availability_mask.join(", ")}]
                        </div>
                      </div>
                    </div>
                    <pre className="tech-pre">
                      {JSON.stringify(buildRedactedJson(result), null, 2)}
                    </pre>
                  </div>
                )}
              </div>
            </>
          )}
        </section>
      </div>
    </div>
  );
}
