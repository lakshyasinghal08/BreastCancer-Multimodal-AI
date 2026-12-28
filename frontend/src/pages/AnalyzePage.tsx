import { useEffect, useRef, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import {
  base64ToFile,
  createCase,
  fetchPreset,
  getCaseDetails,
  listCases,
  runPrediction,
} from "../services/api";
import { ClinicalSafetyBanner } from "../components/ClinicalSafetyBanner";
import { PageSkeleton } from "../components/ErrorBoundary";
import { useToast } from "../hooks/useToast";
import type { CaseDetailResponse, CaseSummaryResponse, PredictResponse, TaskType } from "../types";
import { validateClientImageFile, validateClientTabularText } from "../utils/validators";

type ImageKey = "mammography" | "ultrasound" | "histopathology" | "mri";
type TabularKey = "clinical" | "ehr" | "rna_cnv";

const IMAGE_SLOTS: Array<{ key: ImageKey; title: string; subtitle: string }> = [
  { key: "mammography", title: "Mammography", subtitle: "CBIS-DDSM scan" },
  { key: "ultrasound", title: "Ultrasound", subtitle: "BUSI B-mode" },
  { key: "histopathology", title: "Histopathology", subtitle: "H&E biopsy tile" },
  { key: "mri", title: "Breast MRI", subtitle: "TCGA DCE slice" },
];

function ImageDropCard({
  label,
  subtitle,
  file,
  error,
  onSelect,
}: {
  label: string;
  subtitle: string;
  file: File | null | undefined;
  error?: string | null;
  onSelect: (f: File | null) => void;
}) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);

  return (
    <div
      role="button"
      tabIndex={0}
      className={`dropzone-card ${dragging ? "dragging" : ""} ${file ? "populated" : ""}`}
      style={error ? { borderColor: "#f43f5e", background: "#fff1f2" } : undefined}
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
        accept=".png,.jpg,.jpeg,.bmp,.tif,.tiff,image/png,image/jpeg"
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
      <div className="dropzone-meta" style={error ? { color: "#be123c", fontWeight: 600 } : file ? { color: "#0f172a", fontWeight: 600 } : undefined}>
        {error ? error : file ? `Ready: ${file.name} (${(file.size / 1024).toFixed(1)} KB)` : subtitle}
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
        style={dragging ? { borderColor: "#0f172a", background: "#eff6ff" } : undefined}
        placeholder={placeholder}
        value={value}
        onChange={(e) => onChange(e.target.value)}
      />
    </div>
  );
}

function confidenceSummaryCopy(res: PredictResponse): { title: string; subtitle: string } {
  const pct = Math.round(res.agreement_pct);
  if (res.mc_std <= 0.08) {
    return {
      title: "High Confidence",
      subtitle: `${pct}% agreement across ${res.mc_passes} repeated checks`,
    };
  }
  if (res.mc_std <= 0.14) {
    return {
      title: "Moderate Confidence",
      subtitle: `${pct}% agreement across ${res.mc_passes} repeated checks`,
    };
  }
  return {
    title: "Uncertain — Defer to Clinician",
    subtitle: `${pct}% agreement across ${res.mc_passes} repeated checks`,
  };
}

export function AnalyzePage() {
  const navigate = useNavigate();
  const { showToast } = useToast();
  const [searchParams] = useSearchParams();
  const linkedCaseId = searchParams.get("caseId") ?? "";
  const [linkedCase, setLinkedCase] = useState<CaseDetailResponse | null>(null);
  const [existingCases, setExistingCases] = useState<CaseSummaryResponse[]>([]);
  const [selectedExistingCaseId, setSelectedExistingCaseId] = useState<string>("");
  const [patientIdentifierInput, setPatientIdentifierInput] = useState("");
  const [taskType, setTaskType] = useState<TaskType>("t_stage");
  const [imageFiles, setImageFiles] = useState<Partial<Record<ImageKey, File | null>>>({});
  const [imageErrors, setImageErrors] = useState<Partial<Record<ImageKey, string | null>>>({});
  const [tabular, setTabular] = useState<Record<TabularKey, string>>({
    clinical: "",
    ehr: "",
    rna_cnv: "",
  });

  const [presetInfo, setPresetInfo] = useState<{
    patientId: string;
    groundTruth: string;
  } | null>(null);
  const [loadingPreset, setLoadingPreset] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [showTechnical, setShowTechnical] = useState(false);

  useEffect(() => {
    listCases()
      .then((rows) => setExistingCases(rows))
      .catch(() => setExistingCases([]));
  }, []);

  useEffect(() => {
    if (!linkedCaseId) {
      setLinkedCase(null);
      return;
    }
    setSelectedExistingCaseId(linkedCaseId);
    getCaseDetails(linkedCaseId)
      .then((c) => {
        setLinkedCase(c);
        setTaskType(c.task_type);
        setPatientIdentifierInput(c.patient_identifier);
      })
      .catch(() => {
        setLinkedCase(null);
      });
  }, [linkedCaseId]);

  const handleSelectImage = (key: ImageKey, file: File | null) => {
    if (!file) {
      setImageFiles((prev) => ({ ...prev, [key]: null }));
      setImageErrors((prev) => ({ ...prev, [key]: null }));
      return;
    }
    const valErr = validateClientImageFile(file);
    if (valErr) {
      setImageErrors((prev) => ({ ...prev, [key]: valErr }));
      setImageFiles((prev) => ({ ...prev, [key]: null }));
      return;
    }
    setImageErrors((prev) => ({ ...prev, [key]: null }));
    setImageFiles((prev) => ({ ...prev, [key]: file }));
  };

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
      setImageErrors({});
      setTabular(nextTab);
      setPresetInfo({
        patientId: preset.patient_id,
        groundTruth: preset.ground_truth_label,
      });

      setSubmitting(true);
      const pred = await runPrediction({
        taskType: preset.task_type,
        demoMode: true,
        imageFiles: nextImgs,
        clinicalText: nextTab.clinical,
        ehrText: nextTab.ehr,
        rnaCnvText: nextTab.rna_cnv,
      });
      setResult(pred);
      showToast("Demo evaluation output generated (not stored in clinical patient records).", "info");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load sample case.");
    } finally {
      setLoadingPreset(false);
      setSubmitting(false);
    }
  };

  const handleAnalyze = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);

    const pendingImgError = Object.values(imageErrors).find((msg) => Boolean(msg));
    if (pendingImgError) {
      setErrorMsg(pendingImgError);
      return;
    }

    const tabChecks: Array<[string, string]> = [
      ["Clinical Biomarkers", tabular.clinical],
      ["EHR Record", tabular.ehr],
      ["Genomic RNA_CNV", tabular.rna_cnv],
    ];
    for (const [lbl, val] of tabChecks) {
      const tabErr = validateClientTabularText(lbl, val);
      if (tabErr) {
        setErrorMsg(tabErr);
        return;
      }
    }

    const hasAnyImage = Object.values(imageFiles).some((f) => Boolean(f));
    const hasAnyTab = tabChecks.some(([, val]) => val.trim().length > 0);
    if (!hasAnyImage && !hasAnyTab) {
      setErrorMsg("Upload at least one imaging scan or structured clinical/genomic record.");
      return;
    }

    setSubmitting(true);
    try {
      let activeCaseId = linkedCaseId || selectedExistingCaseId;
      const effPatientIdent =
        linkedCase?.patient_identifier ||
        patientIdentifierInput.trim() ||
        `CASE-${new Date().toISOString().slice(0, 10)}-${Math.floor(100 + Math.random() * 900)}`;

      if (!activeCaseId) {
        const createdCase = await createCase({
          patient_identifier: effPatientIdent,
          task_type: taskType,
        });
        activeCaseId = createdCase.id;
      }

      const pred = await runPrediction({
        taskType,
        caseId: activeCaseId,
        patientIdentifier: effPatientIdent,
        imageFiles,
        clinicalText: tabular.clinical,
        ehrText: tabular.ehr,
        rnaCnvText: tabular.rna_cnv,
      });
      setResult(pred);
      if (pred.report_id) {
        showToast("Diagnostic report generated and saved.", "success");
        navigate(`/results/${encodeURIComponent(pred.report_id)}`, {
          state: { liveResult: pred, patientIdentifier: effPatientIdent },
        });
      }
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

  const confCopy = result ? confidenceSummaryCopy(result) : null;

  return (
    <div>
      <div style={{ marginBottom: "1.5rem", display: "flex", justifyContent: "space-between", alignItems: "flex-end", flexWrap: "wrap", gap: "1rem" }}>
        <div>
          <h1 style={{ margin: 0, fontSize: "1.65rem", fontWeight: 800, letterSpacing: "-0.025em" }}>
            Analyze Case
          </h1>
          <p className="card-sub" style={{ marginTop: "0.3rem", marginBottom: 0 }}>
            Supply any combination of available patient scans or lab records—missing modalities are safely ignored with zero errors.
          </p>
        </div>
        <Link to="/workspace" className="btn">
          ← Back to Dashboard
        </Link>
      </div>

      {/* Part D: Visual Clinical Workflow Stepper */}
      <nav aria-label="Clinical analysis steps" className="workflow-stepper">
        {[
          { step: "1. Patient", done: Boolean(linkedCase || patientIdentifierInput.trim()) },
          { step: "2. Case", done: Boolean(linkedCase || selectedExistingCaseId) },
          { step: "3. Modality Upload", done: Object.values(imageFiles).some(Boolean) || Object.values(tabular).some((v) => v.trim().length > 0) },
          { step: "4. Live Inference", done: submitting || Boolean(result) },
          { step: "5. Report & XAI", done: Boolean(result?.report_id) },
        ].map((item) => (
          <div key={item.step} className={`stepper-chip ${item.done ? "is-done" : ""}`}>
            <span className="stepper-dot">{item.done ? "✓" : "•"}</span>
            <span>{item.step}</span>
          </div>
        ))}
      </nav>

      {linkedCase && (
        <div
          style={{
            marginBottom: "1rem",
            padding: "0.75rem 1rem",
            background: "#eff6ff",
            border: "1px solid #bfdbfe",
            borderRadius: "10px",
            fontSize: "0.86rem",
            color: "#1e3a8a",
          }}
        >
          <strong>Linked Workspace Case:</strong> {linkedCase.patient_identifier} ({linkedCase.task_type}) — Results will save directly to this patient case history.
        </div>
      )}

      {presetInfo && !result?.report_id && result && (
        <div
          style={{
            marginBottom: "1rem",
            padding: "0.75rem 1rem",
            background: "#fffbeb",
            border: "1px solid #fde68a",
            borderRadius: "10px",
            fontSize: "0.86rem",
            color: "#92400e",
          }}
        >
          <strong>DEMO DATA (Evaluation Preset: {presetInfo.patientId}):</strong> Generated live from local held-out benchmark cohorts and strictly excluded from persisted patient records.
        </div>
      )}

      {result?.report_id && (
        <div
          style={{
            marginBottom: "1rem",
            padding: "0.75rem 1rem",
            background: "#ecfdf5",
            border: "1px solid #a7f3d0",
            borderRadius: "10px",
            fontSize: "0.86rem",
            color: "#065f46",
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            flexWrap: "wrap",
            gap: "0.5rem",
          }}
        >
          <span>
            <strong>Saved to Case History:</strong> Report <code>{result.report_id.slice(0, 10)}</code> linked to Case <code>{result.case_id?.slice(0, 10)}</code>.
          </span>
          <Link to="/workspace" className="text-link-strong">
            View Saved Reports →
          </Link>
        </div>
      )}

      <div className="analyze-grid">
        {/* Left Acquisition Card */}
        <aside className="saas-card" aria-label="Patient Modality Inputs">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
            <h2 className="card-h" style={{ marginBottom: 0 }}>Evaluation Demo Presets</h2>
            <span className="status-badge is-created">DEMO DATA</span>
          </div>
          <p className="card-sub" style={{ marginTop: "0.3rem" }}>
            Load held-out anonymized evaluation presets for demonstration (clearly separated from clinical patient workups).
          </p>
          <div style={{ display: "flex", flexDirection: "column", gap: "0.45rem" }}>
            <button
              type="button"
              className="btn"
              disabled={loadingPreset || submitting}
              onClick={() => void handleLoadPreset("tcga_complete")}
            >
              Demo A: Complete Record (4 Modalities)
            </button>
            <button
              type="button"
              className="btn"
              disabled={loadingPreset || submitting}
              onClick={() => void handleLoadPreset("tcga_missing")}
            >
              Demo B: Missing MRI &amp; Lab Report
            </button>
            <button
              type="button"
              className="btn"
              disabled={loadingPreset || submitting}
              onClick={() => void handleLoadPreset("screening_multimodal")}
            >
              Demo C: Screening Exam (Mammo + US + FNA)
            </button>
          </div>

          {presetInfo && (
            <div
              style={{
                marginTop: "0.85rem",
                padding: "0.65rem 0.8rem",
                background: "#fffbeb",
                border: "1px solid #fde68a",
                borderRadius: "10px",
                fontSize: "0.79rem",
              }}
            >
              <div><strong>DEMO PRESET:</strong> {presetInfo.patientId}</div>
              <div><strong>Benchmark Label:</strong> {presetInfo.groundTruth}</div>
            </div>
          )}

          <form onSubmit={(e) => void handleAnalyze(e)}>
            {!linkedCase && (
              <>
                {existingCases.length > 0 && (
                  <>
                    <div className="section-overline">Link to Existing Case (Optional)</div>
                    <select
                      className="select-field"
                      aria-label="Link to Existing Case"
                      value={selectedExistingCaseId}
                      onChange={(e) => setSelectedExistingCaseId(e.target.value)}
                    >
                      <option value="">+ Create new case automatically below</option>
                      {existingCases.map((c) => (
                        <option key={c.id} value={c.id}>
                          {c.patient_identifier} — {c.task_type} ({c.status})
                        </option>
                      ))}
                    </select>
                  </>
                )}
                {!selectedExistingCaseId && (
                  <>
                    <div className="section-overline">Patient Identifier</div>
                    <input
                      type="text"
                      className="input-field"
                      style={{ marginBottom: "0.5rem" }}
                      placeholder="e.g., CLIN-2026-001 (auto-assigned if blank)"
                      value={patientIdentifierInput}
                      onChange={(e) => setPatientIdentifierInput(e.target.value)}
                    />
                  </>
                )}
              </>
            )}
            <div className="section-overline">Clinical Question</div>
            <select
              className="select-field"
              aria-label="Clinical Question"
              value={taskType}
              onChange={(e) => setTaskType(e.target.value as TaskType)}
            >
              <option value="diagnosis">Malignancy Screening (Benign vs. Malignant)</option>
              <option value="t_stage">Tumor Staging (Early T1 vs. T2+)</option>
              <option value="survival">Follow-Up Survival Risk (EHR)</option>
            </select>

            <div className="section-overline">Imaging Scans (Any Subset)</div>
            <div className="dropzone-grid">
              {IMAGE_SLOTS.map((slot) => (
                <ImageDropCard
                  key={slot.key}
                  label={slot.title}
                  subtitle={slot.subtitle}
                  file={imageFiles[slot.key]}
                  error={imageErrors[slot.key]}
                  onSelect={(f) => handleSelectImage(slot.key, f)}
                />
              ))}
            </div>

            <div className="section-overline">Lab &amp; Clinical Records (Optional CSV/JSON)</div>
            <TabularDropField
              id="clin-csv"
              label="Clinical Biomarkers (WBCD)"
              placeholder='Drop .csv/.json or paste row: {"radius_mean": 17.99, ...}'
              value={tabular.clinical}
              onChange={(val) => setTabular((prev) => ({ ...prev, clinical: val }))}
            />
            <TabularDropField
              id="ehr-csv"
              label="Electronic Health Record (BRCA)"
              placeholder='Drop .csv/.json or paste row: {"Age": 54, "ER status": "Positive", ...}'
              value={tabular.ehr}
              onChange={(val) => setTabular((prev) => ({ ...prev, ehr: val }))}
            />
            <TabularDropField
              id="rna-csv"
              label="Genomic Expression (RNA_CNV)"
              placeholder="Drop .csv/.json or paste 331 genes / 16 PCA coords"
              value={tabular.rna_cnv}
              onChange={(val) => setTabular((prev) => ({ ...prev, rna_cnv: val }))}
            />

            <button
              type="submit"
              className="btn btn-navy"
              style={{ width: "100%", padding: "0.78rem 1rem", marginTop: "0.5rem" }}
              disabled={submitting || loadingPreset}
            >
              {submitting && <span className="spinner" aria-hidden="true" />}
              {submitting ? "Running MammoSense Analysis..." : "Run Case Analysis"}
            </button>
          </form>
        </aside>

        {/* Right Plain-English Clinical Results */}
        <section aria-label="Clinical Decision Output">
          {errorMsg && (
            <div className="error-panel" role="alert">
              <div>
                <strong>Analysis Alert:</strong> {errorMsg}
              </div>
              <button type="button" className="btn btn-xs" onClick={() => setErrorMsg(null)}>
                Dismiss
              </button>
            </div>
          )}

          {submitting && !result ? (
            <PageSkeleton cards={3} />
          ) : !result ? (
            <div className="saas-card" style={{ padding: "3.25rem 2rem", textAlign: "center" }}>
              <h2 className="card-h" style={{ fontSize: "1.18rem" }}>
                Select a Quick-Load Sample or Upload Scans
              </h2>
              <p className="card-sub" style={{ maxWidth: "520px", margin: "0.5rem auto 0 auto" }}>
                Compare <strong>Sample A (Complete Record)</strong> against <strong>Sample B (Missing MRI &amp; Lab Report)</strong> to see how MammoSense adapts its confidence and assigns missing exams 0% influence.
              </p>
            </div>
          ) : (
            <>
              {/* 1. Primary Decision & Plain-English Triage */}
              <div className={`decision-hero ${result.triage_code}`} role="status">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "1rem", flexWrap: "wrap" }}>
                  <div style={{ maxWidth: "520px" }}>
                    <span className={`triage-badge ${result.triage_code}`}>
                      {result.triage_action_headline.replace("Action Required: ", "")}
                    </span>
                    <h2 style={{ margin: "0.75rem 0 0.3rem 0", fontSize: "1.35rem", fontWeight: 800 }}>
                      {result.triage_risk_band}
                    </h2>
                    <p style={{ margin: 0, fontSize: "0.88rem", color: "#334155" }}>
                      {result.triage_rationale}
                    </p>
                  </div>

                  <div style={{ textAlign: "right" }}>
                    <div style={{ fontSize: "0.75rem", fontWeight: 600, color: "#64748b" }}>
                      Calibrated Likelihood
                    </div>
                    <div className="tabular-nums" style={{ fontSize: "2.3rem", fontWeight: 800, letterSpacing: "-0.03em", lineHeight: 1.1 }}>
                      {(result.calibrated_probability * 100).toFixed(1)}%
                    </div>
                    <div style={{ fontSize: "0.76rem", color: "#64748b", marginTop: "0.2rem" }}>
                      {result.predicted_class}
                    </div>
                  </div>
                </div>

                {/* 2. Model Confidence & Next Step */}
                <div className="hero-metrics">
                  <div>
                    <div style={{ fontSize: "0.73rem", fontWeight: 600, color: "#64748b" }}>
                      Model Confidence
                    </div>
                    <div style={{ fontWeight: 700, fontSize: "1rem", marginTop: "0.18rem" }}>
                      {confCopy?.title}
                    </div>
                    <div style={{ fontSize: "0.79rem", color: "#334155", marginTop: "0.12rem" }}>
                      {confCopy?.subtitle}
                    </div>
                    <span className="tech-pill tabular-nums">&sigma; = {result.mc_std.toFixed(3)}</span>
                  </div>

                  <div>
                    <div style={{ fontSize: "0.73rem", fontWeight: 600, color: "#64748b" }}>
                      Recommended Clinical Action
                    </div>
                    <div style={{ fontSize: "0.84rem", fontWeight: 600, color: "#0f172a", marginTop: "0.22rem" }}>
                      {result.recommended_next_step}
                    </div>
                  </div>

                  <div>
                    <div style={{ fontSize: "0.73rem", fontWeight: 600, color: "#64748b" }}>
                      Inputs Evaluated &amp; Speed
                    </div>
                    <div style={{ fontWeight: 700, fontSize: "0.98rem", marginTop: "0.18rem" }}>
                      {result.active_modality_count} of 7 Clinical Sources Used
                    </div>
                    <div style={{ fontSize: "0.78rem", color: "#334155", marginTop: "0.12rem" }}>
                      {7 - result.active_modality_count} missing input(s) safely ignored
                    </div>
                    <span className="tech-pill tabular-nums">{result.inference_latency_ms.toFixed(0)} ms runtime</span>
                  </div>
                </div>
              </div>

              {/* 3. Active vs. Safely Ignored Inputs */}
              <div className="saas-card">
                <h3 className="card-h">How Each Clinical Input Influenced This Decision</h3>
                <p className="card-sub">
                  Missing tests are cleanly excluded with <strong>0% influence</strong>—only provided exams contribute to attention weights.
                </p>
                {result.modality_breakdown.map((m) => (
                  <div className="gate-row" key={m.modality_key}>
                    <div>
                      <div style={{ fontWeight: m.present ? 700 : 500, color: m.present ? "#0f172a" : "#64748b" }}>
                        {m.display_name}
                      </div>
                      <div style={{ fontSize: "0.75rem", color: m.present ? "#334155" : "#94a3b8" }}>
                        {m.present
                          ? `Used in assessment (${m.influence_pct.toFixed(1)}% contribution)`
                          : "Not Provided — Safely Ignored (0% influence on this prediction)"}
                      </div>
                    </div>
                    <div className="weight-track" aria-hidden="true">
                      <div className="weight-fill" style={{ width: `${Math.min(100, m.influence_pct)}%` }} />
                    </div>
                    <div style={{ textAlign: "right" }}>
                      <span className="tech-pill tabular-nums" style={{ marginTop: 0 }}>
                        w = {m.attention_weight.toFixed(2)}
                      </span>
                    </div>
                  </div>
                ))}
              </div>

              {/* 4. Visual Evidence */}
              <div className="saas-card">
                <h3 className="card-h">Visual &amp; Biomarker Evidence</h3>
                <p className="card-sub">
                  Warm red highlights show the tissue regions the imaging model focused on; feature bars explain which lab values raised or lowered risk.
                </p>

                {result.gradcam_overlays.map((gc) => (
                  <div className="gradcam-card" key={gc.modality_key}>
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.84rem", fontWeight: 700 }}>
                      <span>{gc.display_name} &mdash; Lesion Focus</span>
                      <span className="tech-pill tabular-nums" style={{ marginTop: 0 }}>
                        Scan-alone probability: {(gc.predicted_modality_prob * 100).toFixed(0)}%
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
                          alt={`${gc.display_name} Grad-CAM`}
                        />
                        <figcaption>Primary Attention (Grad-CAM)</figcaption>
                      </figure>
                      <figure>
                        <img
                          src={`data:image/png;base64,${gc.gradcam_pp_overlay_base64}`}
                          alt={`${gc.display_name} Grad-CAM++`}
                        />
                        <figcaption>Fine Detail (Grad-CAM++)</figcaption>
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
                        <span>{bundle.display_name} &mdash; Top Drivers</span>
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
              <div className="accordion-card">
                <button
                  type="button"
                  className="accordion-trigger"
                  aria-expanded={showTechnical}
                  onClick={() => setShowTechnical((v) => !v)}
                >
                  <div>
                    <div style={{ fontSize: "0.9rem", fontWeight: 700 }}>Technical Details</div>
                    <div style={{ fontSize: "0.78rem", color: "#64748b" }}>
                      Raw logits, Temperature Scaling, binary mask Mᵢ, uncertainty variance, and API JSON payload.
                    </div>
                  </div>
                  <span className="btn btn-xs">{showTechnical ? "Hide" : "Show"}</span>
                </button>

                {showTechnical && (
                  <div style={{ marginTop: "1rem", paddingTop: "1rem", borderTop: "1px solid #e2e8f0" }}>
                    <div className="hero-metrics" style={{ marginTop: 0, paddingTop: 0, borderTop: "none", marginBottom: "1rem" }}>
                      <div>
                        <div style={{ fontSize: "0.73rem", color: "#64748b" }}>Raw Logits</div>
                        <div className="tabular-nums" style={{ fontWeight: 700 }}>
                          [{result.raw_logits[0]}, {result.raw_logits[1]}]
                        </div>
                      </div>
                      <div>
                        <div style={{ fontSize: "0.73rem", color: "#64748b" }}>Temperature &amp; Raw Prob</div>
                        <div className="tabular-nums" style={{ fontWeight: 700 }}>
                          T = {result.temperature_used.toFixed(4)} / {(result.raw_probability * 100).toFixed(2)}%
                        </div>
                      </div>
                      <div>
                        <div style={{ fontSize: "0.73rem", color: "#64748b" }}>Mask Vector Mᵢ &amp; Entropy</div>
                        <div className="tabular-nums" style={{ fontWeight: 700 }}>
                          [{result.availability_mask.join(", ")}] &middot; H = {result.predictive_entropy.toFixed(4)}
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

      <div style={{ marginTop: "1.35rem" }}>
        <ClinicalSafetyBanner compact />
      </div>
    </div>
  );
}
