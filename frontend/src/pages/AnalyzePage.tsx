import { useEffect, useRef, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import {
  base64ToFile,
  createCase,
  fetchDemoCase,
  fetchDemoCases,
  getCaseDetails,
  listCases,
  runPrediction,
} from "../services/api";
import { ClinicalSafetyBanner } from "../components/ClinicalSafetyBanner";
import { PageSkeleton, RetryableError } from "../components/ErrorBoundary";
import { useAuth } from "../hooks/useAuth";
import { useToast } from "../hooks/useToast";
import type {
  CaseDetailResponse,
  CaseSummaryResponse,
  DemoCaseListItem,
  DemoCasePayloadResponse,
  PredictResponse,
  TaskType,
} from "../types";
import { saveDemoSession } from "../utils/demoSession";
import { formatModalityLabel, validateClientImageFile, validateClientTabularText } from "../utils/validators";

type ImageKey = "mammography" | "ultrasound" | "histopathology" | "mri";
type TabularKey = "clinical" | "ehr" | "rna_cnv";
type InputMode = "upload" | "sample";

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
      <div
        className="dropzone-meta"
        style={error ? { color: "#be123c", fontWeight: 600 } : file ? { color: "#0f172a", fontWeight: 600 } : undefined}
      >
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
  const { isAuthenticated } = useAuth();
  const [searchParams, setSearchParams] = useSearchParams();

  const linkedCaseId = searchParams.get("caseId") ?? "";
  const urlMode = searchParams.get("mode");
  const initialMode: InputMode =
    urlMode === "sample"
      ? "sample"
      : urlMode === "upload" || linkedCaseId
        ? "upload"
        : isAuthenticated
          ? "upload"
          : "sample";

  const [inputMode, setInputMode] = useState<InputMode>(initialMode);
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

  // Sample Data Mode State
  const [demoCases, setDemoCases] = useState<DemoCaseListItem[]>([]);
  const [demoCatalogLoading, setDemoCatalogLoading] = useState(false);
  const [demoCatalogError, setDemoCatalogError] = useState<string | null>(null);
  const [selectedDemoId, setSelectedDemoId] = useState<string>("");
  const [loadedDemoCase, setLoadedDemoCase] = useState<DemoCasePayloadResponse | null>(null);
  const [demoFiles, setDemoFiles] = useState<Partial<Record<ImageKey, File | null>>>({});
  const [demoTabular, setDemoTabular] = useState<Record<TabularKey, string>>({
    clinical: "",
    ehr: "",
    rna_cnv: "",
  });
  const [loadingDemoCase, setLoadingDemoCase] = useState(false);

  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [showTechnical, setShowTechnical] = useState(false);

  useEffect(() => {
    if (urlMode === "sample" || urlMode === "upload") {
      setInputMode(urlMode);
    }
  }, [urlMode]);

  useEffect(() => {
    if (!isAuthenticated) {
      setExistingCases([]);
      return;
    }
    listCases()
      .then((rows) => setExistingCases(rows))
      .catch(() => setExistingCases([]));
  }, [isAuthenticated]);

  useEffect(() => {
    if (!linkedCaseId || !isAuthenticated) {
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
  }, [linkedCaseId, isAuthenticated]);

  const loadDemoCatalog = () => {
    setDemoCatalogLoading(true);
    setDemoCatalogError(null);
    fetchDemoCases()
      .then((res) => {
        setDemoCases(res.cases);
        if (res.cases.length > 0 && !selectedDemoId) {
          setSelectedDemoId(res.cases[0].demo_case_id);
        }
      })
      .catch((err) => {
        setDemoCatalogError(err instanceof Error ? err.message : "Failed to load demo showcase cases.");
      })
      .finally(() => setDemoCatalogLoading(false));
  };

  useEffect(() => {
    loadDemoCatalog();
  }, []);

  const handleModeSwitch = (mode: InputMode) => {
    setInputMode(mode);
    setErrorMsg(null);
    const nextParams = new URLSearchParams(searchParams);
    nextParams.set("mode", mode);
    setSearchParams(nextParams, { replace: true });
  };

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

  const handleLoadDemoCase = async (demoCaseId: string) => {
    setErrorMsg(null);
    setSelectedDemoId(demoCaseId);
    setLoadingDemoCase(true);
    try {
      const loaded = await fetchDemoCase(demoCaseId);
      const nextImgs: Partial<Record<ImageKey, File | null>> = {};
      for (const im of loaded.images) {
        nextImgs[im.modality_key as ImageKey] = base64ToFile(
          im.base64_data,
          im.filename,
          im.content_type
        );
      }
      const nextTab: Record<TabularKey, string> = {
        clinical: loaded.clinical_data ? JSON.stringify(loaded.clinical_data) : "",
        ehr: loaded.ehr_data ? JSON.stringify(loaded.ehr_data) : "",
        rna_cnv: loaded.rna_cnv_data ? JSON.stringify(loaded.rna_cnv_data) : "",
      };
      setLoadedDemoCase(loaded);
      setDemoFiles(nextImgs);
      setDemoTabular(nextTab);
      showToast(`Loaded modalities for ${loaded.patient.demo_patient_id}. Ready to run AI pipeline.`, "info");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load demo modalities.");
    } finally {
      setLoadingDemoCase(false);
    }
  };

  const handleRunDemoPipeline = async () => {
    if (!loadedDemoCase) return;
    setErrorMsg(null);

    const hasAnyImg = Object.values(demoFiles).some((f) => Boolean(f));
    const hasAnyTab = Object.values(demoTabular).some((t) => t.trim().length > 0);
    if (!hasAnyImg && !hasAnyTab) {
      setErrorMsg("At least one sample modality must remain enabled to run the pipeline.");
      return;
    }

    setSubmitting(true);
    try {
      const pred = await runPrediction({
        taskType: loadedDemoCase.task_type,
        demoMode: true,
        imageFiles: demoFiles,
        clinicalText: demoTabular.clinical,
        ehrText: demoTabular.ehr,
        rnaCnvText: demoTabular.rna_cnv,
      });

      const sessionPayload = {
        demoCase: loadedDemoCase,
        result: pred,
        generatedAt: new Date().toISOString(),
      };
      saveDemoSession(sessionPayload);
      showToast("Demo AI inference completed (not saved to clinical patient records).", "success");
      navigate("/results/demo", { state: { demoSession: sessionPayload } });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Demo inference failed.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleAnalyzeUpload = async (e: React.FormEvent) => {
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

      if (isAuthenticated && !activeCaseId) {
        const createdCase = await createCase({
          patient_identifier: effPatientIdent,
          task_type: taskType,
        });
        activeCaseId = createdCase.id;
      }

      const pred = await runPrediction({
        taskType,
        caseId: isAuthenticated ? activeCaseId : undefined,
        patientIdentifier: isAuthenticated ? effPatientIdent : undefined,
        demoMode: !isAuthenticated,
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
      } else {
        showToast("Anonymous transient analysis complete (sign in to save to hospital records).", "info");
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
      <div
        style={{
          marginBottom: "1.35rem",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "flex-end",
          flexWrap: "wrap",
          gap: "1rem",
        }}
      >
        <div>
          <h1 style={{ margin: 0, fontSize: "1.65rem", fontWeight: 800, letterSpacing: "-0.025em" }}>
            AI Multimodal Analysis
          </h1>
          <p className="card-sub" style={{ marginTop: "0.3rem", marginBottom: 0 }}>
            Upload your own clinical modalities or try MammoSense live with pre-configured sample patient data—missing modalities are safely masked to 0%.
          </p>
        </div>
        <Link to={isAuthenticated ? "/workspace" : "/"} className="btn">
          ← {isAuthenticated ? "Back to Dashboard" : "Back to Home"}
        </Link>
      </div>

      {/* Clear Two-Option Selector */}
      <div className="saas-card" style={{ marginBottom: "1.2rem", padding: "1rem 1.15rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.85rem" }}>
          <div>
            <div style={{ fontSize: "0.74rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.05em", color: "#64748b" }}>
              Select Evaluation Input Source
            </div>
            <div style={{ fontSize: "0.95rem", fontWeight: 700, color: "#0f172a", marginTop: "0.15rem" }}>
              {inputMode === "sample"
                ? "Option 2 Active: Try With Sample Data (Public Evaluation Mode)"
                : "Option 1 Active: Upload Your Own Data"}
            </div>
          </div>

          <div className="tab-pill-bar" role="tablist" aria-label="Analysis input mode">
            <button
              type="button"
              role="tab"
              aria-selected={inputMode === "upload"}
              className={`tab-pill ${inputMode === "upload" ? "is-active" : ""}`}
              onClick={() => handleModeSwitch("upload")}
            >
              Option 1: Upload Your Own Data
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={inputMode === "sample"}
              className={`tab-pill ${inputMode === "sample" ? "is-active" : ""}`}
              onClick={() => handleModeSwitch("sample")}
            >
              Option 2: Use Sample Data
            </button>
          </div>
        </div>
      </div>

      {errorMsg && (
        <div className="error-panel" role="alert" style={{ marginBottom: "1rem" }}>
          <div>
            <strong>Analysis Alert:</strong> {errorMsg}
          </div>
          <button type="button" className="btn btn-xs" onClick={() => setErrorMsg(null)}>
            Dismiss
          </button>
        </div>
      )}

      {inputMode === "sample" ? (
        /* ==================== OPTION 2: USE SAMPLE DATA FLOW ==================== */
        <div>
          <div
            style={{
              marginBottom: "1.15rem",
              padding: "0.85rem 1.05rem",
              background: "#fffbeb",
              border: "1px solid #fcd34d",
              borderRadius: "12px",
              color: "#92400e",
              fontSize: "0.87rem",
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              flexWrap: "wrap",
              gap: "0.6rem",
            }}
          >
            <div>
              <strong>Synthetic Demo Data - Not For Clinical Use:</strong> Sample personas below pair synthetic demo patient metadata with held-out model-compatible inputs to run the real PyTorch pipeline live. Demo evaluations are strictly separated from hospital databases.
            </div>
            <span className="status-badge is-created">DEMO EVALUATION</span>
          </div>

          <nav aria-label="Demo evaluation workflow steps" className="workflow-stepper">
            {[
              { step: "1. Select Demo Case", done: Boolean(selectedDemoId) },
              { step: "2. Load Demo Modalities", done: Boolean(loadedDemoCase) },
              { step: "3. Run AI Pipeline", done: submitting },
              { step: "4. View Demo Result & PDF", done: false },
            ].map((item) => (
              <div key={item.step} className={`stepper-chip ${item.done ? "is-done" : ""}`}>
                <span className="stepper-dot">{item.done ? "✓" : "•"}</span>
                <span>{item.step}</span>
              </div>
            ))}
          </nav>

          {demoCatalogLoading ? (
            <PageSkeleton cards={2} />
          ) : demoCatalogError ? (
            <RetryableError message={demoCatalogError} onRetry={loadDemoCatalog} />
          ) : (
            <div className="analyze-grid">
              {/* Left: Step 1 Demo Patient & Case Selector */}
              <aside className="saas-card" aria-label="Demo Case Catalog">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.5rem" }}>
                  <h2 className="card-h" style={{ marginBottom: 0 }}>1. Select Demo Patient &amp; Case</h2>
                  <span className="tech-pill" style={{ marginTop: 0 }}>{demoCases.length} Cases</span>
                </div>
                <p className="card-sub" style={{ marginTop: "0.3rem" }}>
                  Choose a scenario and click <strong>Load Demo Modalities</strong> to inspect the inputs before running inference.
                </p>

                <div style={{ display: "flex", flexDirection: "column", gap: "0.75rem" }}>
                  {demoCases.map((dc) => {
                    const isSelected = loadedDemoCase?.demo_case_id === dc.demo_case_id || selectedDemoId === dc.demo_case_id;
                    const isLoaded = loadedDemoCase?.demo_case_id === dc.demo_case_id;
                    return (
                      <div
                        key={dc.demo_case_id}
                        style={{
                          border: isLoaded ? "2px solid #0f172a" : isSelected ? "1.5px solid #475569" : "1px solid #e2e8f0",
                          borderRadius: "12px",
                          padding: "0.9rem",
                          background: isLoaded ? "#f8fafc" : "#ffffff",
                        }}
                      >
                        <div style={{ display: "flex", justifyContent: "space-between", gap: "0.5rem", alignItems: "flex-start", flexWrap: "wrap" }}>
                          <span className="tech-pill" style={{ marginTop: 0, background: "#fef3c7", color: "#92400e", borderColor: "#fde68a" }}>
                            {dc.patient.demo_patient_id} &bull; Age {dc.patient.age_years}
                          </span>
                          <span className="status-badge is-created">
                            {dc.available_modalities.length}/7 Active
                          </span>
                        </div>

                        <div style={{ fontWeight: 700, fontSize: "0.93rem", color: "#0f172a", marginTop: "0.45rem" }}>
                          {dc.title}
                        </div>
                        <div style={{ fontSize: "0.79rem", color: "#475569", marginTop: "0.2rem" }}>
                          {dc.subtitle}
                        </div>
                        <p style={{ fontSize: "0.77rem", color: "#64748b", margin: "0.45rem 0" }}>
                          {dc.description}
                        </p>

                        <div style={{ display: "flex", flexWrap: "wrap", gap: "0.3rem", marginBottom: "0.65rem" }}>
                          {dc.available_modalities.map((m) => (
                            <span key={m} className="status-badge is-done">
                              ✓ {formatModalityLabel(m)}
                            </span>
                          ))}
                        </div>

                        <button
                          type="button"
                          className={`btn ${isLoaded ? "btn-navy" : ""}`}
                          style={{ width: "100%" }}
                          disabled={loadingDemoCase || submitting}
                          onClick={() => void handleLoadDemoCase(dc.demo_case_id)}
                        >
                          {loadingDemoCase && selectedDemoId === dc.demo_case_id
                            ? "Loading Modalities..."
                            : isLoaded
                              ? "Reload Demo Modalities ✓"
                              : "Load Demo Modalities"}
                        </button>
                      </div>
                    );
                  })}
                </div>
              </aside>

              {/* Right: Step 2 Preview Loaded Modalities + Step 3 Run Existing AI Pipeline */}
              <section aria-label="Loaded Demo Modalities Workspace">
                {!loadedDemoCase ? (
                  <div className="saas-card" style={{ padding: "3rem 2rem", textAlign: "center" }}>
                    <span className="hero-pill" style={{ marginBottom: "0.7rem" }}>
                      Synthetic Demo Data - Not For Clinical Use
                    </span>
                    <h2 className="card-h" style={{ fontSize: "1.2rem" }}>
                      2. Load a Sample Patient Case to Begin
                    </h2>
                    <p className="card-sub" style={{ maxWidth: "520px", margin: "0.45rem auto 1.2rem auto" }}>
                      Select any Demo Case on the left and click <strong>Load Demo Modalities</strong>. MammoSense will load real scans and tabular records into the existing PyTorch pipeline—no files required on your computer.
                    </p>
                    {demoCases.length > 0 && (
                      <button
                        type="button"
                        className="btn btn-navy"
                        disabled={loadingDemoCase}
                        onClick={() => void handleLoadDemoCase(demoCases[0].demo_case_id)}
                      >
                        Quick-Load {demoCases[0].patient.demo_patient_id} →
                      </button>
                    )}
                  </div>
                ) : (
                  <div className="saas-card">
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "0.8rem", flexWrap: "wrap", marginBottom: "0.9rem" }}>
                      <div>
                        <span className="status-badge is-created" style={{ background: "#fef3c7", color: "#92400e", borderColor: "#fde68a" }}>
                          {loadedDemoCase.safety_label}
                        </span>
                        <h2 className="card-h" style={{ marginTop: "0.45rem", marginBottom: "0.2rem" }}>
                          2. Loaded Demo Modalities — {loadedDemoCase.patient.demo_patient_id}
                        </h2>
                        <div style={{ fontSize: "0.84rem", color: "#334155" }}>
                          {loadedDemoCase.patient.clinical_profile} &bull; Task: <strong>{loadedDemoCase.task_type.toUpperCase()}</strong>
                        </div>
                      </div>

                      <button
                        type="button"
                        className="btn btn-navy btn-lg"
                        disabled={submitting || loadingDemoCase}
                        onClick={() => void handleRunDemoPipeline()}
                      >
                        {submitting && <span className="spinner" aria-hidden="true" />}
                        {submitting ? "Running AI Pipeline..." : "3. Run AI Pipeline →"}
                      </button>
                    </div>

                    <div
                      style={{
                        padding: "0.75rem 0.9rem",
                        background: "#f8fafc",
                        border: "1px solid #e2e8f0",
                        borderRadius: "10px",
                        fontSize: "0.82rem",
                        color: "#334155",
                        marginBottom: "1rem",
                      }}
                    >
                      <strong>Synthetic Demo Metadata:</strong> {loadedDemoCase.patient.display_name} (Age {loadedDemoCase.patient.age_years}) &bull;{" "}
                      <span>{loadedDemoCase.ground_truth_label}</span>
                      <div style={{ fontSize: "0.76rem", color: "#64748b", marginTop: "0.2rem" }}>
                        You may omit any loaded modality below before running to interactively verify missing-modality resilience.
                      </div>
                    </div>

                    {/* Loaded Image Modalities Preview */}
                    <div className="section-overline">Loaded Imaging Modalities</div>
                    <div className="grid-2" style={{ gap: "0.75rem", marginBottom: "1rem" }}>
                      {IMAGE_SLOTS.map((slot) => {
                        const f = demoFiles[slot.key];
                        const b64Meta = loadedDemoCase.images.find((im) => im.modality_key === slot.key);
                        return (
                          <div
                            key={slot.key}
                            style={{
                              border: f ? "1px solid #cbd5e1" : "1px dashed #e2e8f0",
                              borderRadius: "10px",
                              padding: "0.75rem",
                              background: f ? "#ffffff" : "#f8fafc",
                            }}
                          >
                            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.4rem" }}>
                              <strong style={{ fontSize: "0.85rem" }}>{slot.title}</strong>
                              {f ? (
                                <button
                                  type="button"
                                  className="btn btn-xs"
                                  onClick={() => setDemoFiles((prev) => ({ ...prev, [slot.key]: null }))}
                                >
                                  Omit (Test Missing)
                                </button>
                              ) : (
                                <span style={{ fontSize: "0.74rem", color: "#94a3b8" }}>Missing (0% mask)</span>
                              )}
                            </div>
                            {f && b64Meta ? (
                              <div style={{ display: "flex", gap: "0.65rem", alignItems: "center" }}>
                                <img
                                  src={`data:${b64Meta.content_type};base64,${b64Meta.base64_data}`}
                                  alt={`${slot.title} sample`}
                                  style={{ width: "56px", height: "56px", objectFit: "cover", borderRadius: "6px", border: "1px solid #e2e8f0" }}
                                />
                                <div style={{ fontSize: "0.76rem", color: "#475569", overflow: "hidden", textOverflow: "ellipsis" }}>
                                  <div style={{ fontWeight: 600, color: "#0f172a" }}>{f.name}</div>
                                  <div>{(f.size / 1024).toFixed(1)} KB &bull; Ready</div>
                                </div>
                              </div>
                            ) : (
                              <div style={{ fontSize: "0.76rem", color: "#94a3b8" }}>
                                Absent in this sample scenario (suppressed to 0.00% attention).
                              </div>
                            )}
                          </div>
                        );
                      })}
                    </div>

                    {/* Loaded Tabular Modalities Preview */}
                    <div className="section-overline">Loaded Structured / Genomic Modalities</div>
                    <div className="grid-3" style={{ gap: "0.75rem", marginBottom: "1.1rem" }}>
                      {(
                        [
                          ["clinical", "Clinical Biomarkers (WBCD)"],
                          ["ehr", "EHR Clinical Record"],
                          ["rna_cnv", "Genomic RNA_CNV (331)"],
                        ] as Array<[TabularKey, string]>
                      ).map(([k, title]) => {
                        const val = demoTabular[k];
                        return (
                          <div
                            key={k}
                            style={{
                              border: val ? "1px solid #cbd5e1" : "1px dashed #e2e8f0",
                              borderRadius: "10px",
                              padding: "0.75rem",
                              background: val ? "#ffffff" : "#f8fafc",
                            }}
                          >
                            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.3rem", marginBottom: "0.35rem" }}>
                              <strong style={{ fontSize: "0.8rem" }}>{title}</strong>
                              {val ? (
                                <button
                                  type="button"
                                  className="btn btn-xs"
                                  onClick={() => setDemoTabular((prev) => ({ ...prev, [k]: "" }))}
                                >
                                  Omit
                                </button>
                              ) : (
                                <span style={{ fontSize: "0.72rem", color: "#94a3b8" }}>Missing</span>
                              )}
                            </div>
                            <div style={{ fontSize: "0.74rem", color: val ? "#334155" : "#94a3b8" }}>
                              {val
                                ? `Loaded JSON (${val.length} chars) — ready for SHAP & fusion`
                                : "Not supplied (masked to 0% weight)"}
                            </div>
                          </div>
                        );
                      })}
                    </div>

                    <div style={{ display: "flex", justifyContent: "flex-end", gap: "0.65rem", flexWrap: "wrap", paddingTop: "0.8rem", borderTop: "1px solid #e2e8f0" }}>
                      <button
                        type="button"
                        className="btn"
                        disabled={loadingDemoCase || submitting}
                        onClick={() => void handleLoadDemoCase(loadedDemoCase.demo_case_id)}
                      >
                        Reset Sample Modalities
                      </button>
                      <button
                        type="button"
                        className="btn btn-navy"
                        disabled={submitting || loadingDemoCase}
                        onClick={() => void handleRunDemoPipeline()}
                      >
                        {submitting && <span className="spinner" aria-hidden="true" />}
                        {submitting ? "Running AI Pipeline..." : "Run Existing AI Pipeline & View Report →"}
                      </button>
                    </div>
                  </div>
                )}
              </section>
            </div>
          )}
        </div>
      ) : (
        /* ==================== OPTION 1: UPLOAD YOUR OWN DATA ==================== */
        <div>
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

          {!isAuthenticated && (
            <div
              style={{
                marginBottom: "1rem",
                padding: "0.75rem 1rem",
                background: "#f8fafc",
                border: "1px solid #cbd5e1",
                borderRadius: "10px",
                fontSize: "0.85rem",
                color: "#334155",
                display: "flex",
                justifyContent: "space-between",
                alignItems: "center",
                flexWrap: "wrap",
                gap: "0.5rem",
              }}
            >
              <span>
                <strong>Guest Upload Mode:</strong> Live inference runs cleanly without sign-in (nothing is persisted). <Link to="/login" className="text-link-strong">Sign in</Link> to save patients &amp; diagnostic reports, or switch to{" "}
                <button type="button" className="btn btn-xs" onClick={() => handleModeSwitch("sample")}>
                  Use Sample Data
                </button>
                .
              </span>
            </div>
          )}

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
            {/* Left Upload Form */}
            <aside className="saas-card" aria-label="Patient Modality Inputs">
              <h2 className="card-h" style={{ marginBottom: "0.2rem" }}>Upload Patient Modalities</h2>
              <p className="card-sub">
                Provide whichever scans or structured lab records are currently available.
              </p>

              <form onSubmit={(e) => void handleAnalyzeUpload(e)}>
                {isAuthenticated && !linkedCase && (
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
                  disabled={submitting}
                >
                  {submitting && <span className="spinner" aria-hidden="true" />}
                  {submitting ? "Running MammoSense Analysis..." : "Run Case Analysis"}
                </button>
              </form>
            </aside>

            {/* Right Results Display for Upload Mode */}
            <section aria-label="Clinical Decision Output">
              {submitting && !result ? (
                <PageSkeleton cards={3} />
              ) : !result ? (
                <div className="saas-card" style={{ padding: "3.25rem 2rem", textAlign: "center" }}>
                  <h2 className="card-h" style={{ fontSize: "1.18rem" }}>
                    Upload Available Patient Modalities
                  </h2>
                  <p className="card-sub" style={{ maxWidth: "520px", margin: "0.5rem auto 1.15rem auto" }}>
                    Upload any subset of imaging scans or structured clinical/genomic CSV/JSON files and click <strong>Run Case Analysis</strong>. Don&apos;t have medical files ready?
                  </p>
                  <button type="button" className="btn btn-navy" onClick={() => handleModeSwitch("sample")}>
                    Switch to Use Sample Data →
                  </button>
                </div>
              ) : (
                <>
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
                            <img src={`data:image/png;base64,${gc.original_image_base64}`} alt={`${gc.display_name} input`} />
                            <figcaption>Original Scan</figcaption>
                          </figure>
                          <figure>
                            <img src={`data:image/png;base64,${gc.gradcam_overlay_base64}`} alt={`${gc.display_name} Grad-CAM`} />
                            <figcaption>Primary Attention (Grad-CAM)</figcaption>
                          </figure>
                          <figure>
                            <img src={`data:image/png;base64,${gc.gradcam_pp_overlay_base64}`} alt={`${gc.display_name} Grad-CAM++`} />
                            <figcaption>Fine Detail (Grad-CAM++)</figcaption>
                          </figure>
                        </div>
                      </div>
                    ))}

                    {result.tabular_attributions.map((bundle) => {
                      const maxAbs = Math.max(...bundle.top_features.map((f) => f.abs_shap_value), 1e-6);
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
      )}

      <div style={{ marginTop: "1.35rem" }}>
        <ClinicalSafetyBanner compact />
      </div>
    </div>
  );
}
