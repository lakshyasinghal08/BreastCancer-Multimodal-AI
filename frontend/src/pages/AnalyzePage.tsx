import { useEffect, useRef, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import {
  base64ToFile,
  createCase,
  fetchDemoCase,
  fetchDemoCases,
  getCaseDetails,
  listCases,
  runDemoCase,
  runPrediction,
} from "../services/api";
import { ClinicalSafetyBanner } from "../components/ClinicalSafetyBanner";
import { PageSkeleton, RetryableError } from "../components/ErrorBoundary";
import { SampleCaseModal } from "../components/SampleCaseModal";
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
import { clearDemoSession, saveDemoSession } from "../utils/demoSession";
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

  // Sample Dataset Library State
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
  const [sampleModalOpen, setSampleModalOpen] = useState(false);
  const [modalBusyId, setModalBusyId] = useState<string | null>(null);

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
        setDemoCatalogError(err instanceof Error ? err.message : "Failed to load Sample Dataset Library.");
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

  const executeDemoPrediction = async (
    demoCaseObj: DemoCasePayloadResponse,
    imgs: Partial<Record<ImageKey, File | null>>,
    tabs: Record<TabularKey, string>
  ) => {
    setSubmitting(true);
    try {
      const pred = await runPrediction({
        taskType: demoCaseObj.task_type,
        demoMode: true,
        imageFiles: imgs,
        clinicalText: tabs.clinical,
        ehrText: tabs.ehr,
        rnaCnvText: tabs.rna_cnv,
      });

      const sessionPayload = {
        demoCase: demoCaseObj,
        result: pred,
        generatedAt: new Date().toISOString(),
      };
      saveDemoSession(sessionPayload);
      showToast(`Completed live AI analysis for ${demoCaseObj.patient_tag}.`, "success");
      navigate("/results/demo", { state: { demoSession: sessionPayload } });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Demo inference failed.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleLoadDemoCase = async (demoCaseId: string, autoRun = false) => {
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

      if (autoRun) {
        await executeDemoPrediction(loaded, nextImgs, nextTab);
      } else {
        showToast(`Populated ${loaded.patient_tag} (${loaded.patient.demo_patient_id}) modalities.`, "info");
      }
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load demo modalities.");
    } finally {
      setLoadingDemoCase(false);
    }
  };

  const handleRunLoadedDemo = async () => {
    if (!loadedDemoCase) return;
    setErrorMsg(null);
    const hasAnyImg = Object.values(demoFiles).some((f) => Boolean(f));
    const hasAnyTab = Object.values(demoTabular).some((t) => t.trim().length > 0);
    if (!hasAnyImg && !hasAnyTab) {
      setErrorMsg("At least one sample modality must remain enabled to run the pipeline.");
      return;
    }
    await executeDemoPrediction(loadedDemoCase, demoFiles, demoTabular);
  };

  const handleResetDemo = () => {
    clearDemoSession();
    setLoadedDemoCase(null);
    setDemoFiles({});
    setDemoTabular({ clinical: "", ehr: "", rna_cnv: "" });
    setErrorMsg(null);
    showToast("Demo workspace reset. Choose any sample patient from the library.", "info");
  };

  const handleOneClickRunDemo = async (demoCaseId: string) => {
    setErrorMsg(null);
    setModalBusyId(demoCaseId);
    setSubmitting(true);
    try {
      const [loaded, runRes] = await Promise.all([
        fetchDemoCase(demoCaseId),
        runDemoCase(demoCaseId),
      ]);
      const sessionPayload = {
        demoCase: loaded,
        result: runRes.result,
        generatedAt: runRes.generated_at,
      };
      saveDemoSession(sessionPayload);
      setSampleModalOpen(false);
      showToast(`Completed live AI analysis for ${loaded.patient_tag}.`, "success");
      navigate(`/results/demo?demoCase=${encodeURIComponent(loaded.demo_case_id)}`, {
        state: { demoSession: sessionPayload },
      });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Demo inference failed.");
    } finally {
      setModalBusyId(null);
      setSubmitting(false);
    }
  };

  const handleLoadAnotherSample = () => {
    if (demoCases.length === 0) return;
    const curIdx = demoCases.findIndex((c) => c.demo_case_id === loadedDemoCase?.demo_case_id);
    const nextCase = demoCases[(curIdx + 1) % demoCases.length];
    void handleLoadDemoCase(nextCase.demo_case_id, false);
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
            Upload your own clinical scans or explore the 10-patient Sample Dataset Library to evaluate missing-modality resilience live.
          </p>
        </div>
        <Link to={isAuthenticated ? "/workspace" : "/"} className="btn">
          ← {isAuthenticated ? "Back to Dashboard" : "Back to Home"}
        </Link>
      </div>

      {/* Mode Switcher: Upload Data vs Use Sample Case */}
      <div className="saas-card" style={{ marginBottom: "1.2rem", padding: "1rem 1.15rem" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.85rem" }}>
          <div>
            <div style={{ fontSize: "0.74rem", fontWeight: 700, textTransform: "uppercase", letterSpacing: "0.05em", color: "#64748b" }}>
              Select Evaluation Input Mode
            </div>
            <div style={{ fontSize: "0.95rem", fontWeight: 700, color: "#0f172a", marginTop: "0.15rem" }}>
              {inputMode === "sample"
                ? "Try Demo Case — Sample Dataset Library (Zero File Upload Required)"
                : "Upload Your Own Data — Custom Clinical / Imaging Assessment"}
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
              Upload Your Own Data
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={inputMode === "sample"}
              className={`tab-pill ${inputMode === "sample" ? "is-active" : ""}`}
              onClick={() => {
                handleModeSwitch("sample");
                setSampleModalOpen(true);
              }}
            >
              Use Sample Data
            </button>
            <button
              type="button"
              className="btn btn-xs"
              onClick={() => setSampleModalOpen(true)}
              style={{ marginLeft: "0.25rem" }}
            >
              Sample Selector Modal
            </button>
          </div>
        </div>
      </div>

      {submitting && (
        <div
          className="saas-card"
          role="status"
          aria-live="polite"
          style={{ marginBottom: "1rem", background: "#eff6ff", borderColor: "#bfdbfe" }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: "0.75rem", marginBottom: "0.5rem" }}>
            <span className="spinner" aria-hidden="true" />
            <strong style={{ color: "#1e3a8a" }}>
              Running Unified 7-Modality Fusion Pipeline (Calibrated Probability + 20-Pass MC Uncertainty + Grad-CAM + SHAP)...
            </strong>
          </div>
          <div className="attention-track" style={{ height: "6px", background: "#dbeafe" }}>
            <div className="attention-fill" style={{ width: "78%", background: "#1d4ed8", transition: "width 0.4s ease" }} />
          </div>
        </div>
      )}

      {errorMsg && (
        <div style={{ marginBottom: "1rem" }}>
          <RetryableError
            message={errorMsg}
            onRetry={() => {
              setErrorMsg(null);
              if (inputMode === "sample" && demoCases.length === 0) {
                loadDemoCatalog();
              }
            }}
            technicalDetail="Check /demo/cases, /predict, and backend connectivity."
          />
        </div>
      )}

      {inputMode === "sample" ? (
        /* ==================== OPTION 2: ENTERPRISE DEMO & SAMPLE DATASET LIBRARY ==================== */
        <div>
          <div
            style={{
              marginBottom: "1.15rem",
              padding: "0.85rem 1.05rem",
              background: "#fffbeb",
              border: "1px solid #fcd34d",
              borderRadius: "12px",
              color: "#92400e",
              fontSize: "0.86rem",
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              flexWrap: "wrap",
              gap: "0.6rem",
            }}
          >
            <div>
              <strong>Synthetic Demo Data - Not For Clinical Use:</strong> Selecting any sample patient automatically populates all modality panels with real held-out cohort inputs and executes the live PyTorch model. Excluded from persisted clinical tables.
            </div>
            <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
              {loadedDemoCase && (
                <>
                  <button type="button" className="btn btn-xs" disabled={submitting || loadingDemoCase} onClick={handleLoadAnotherSample}>
                    Load Another Sample
                  </button>
                  <button type="button" className="btn btn-xs" disabled={submitting || loadingDemoCase} onClick={handleResetDemo}>
                    Reset Demo
                  </button>
                </>
              )}
            </div>
          </div>

          <nav aria-label="Demo evaluation workflow steps" className="workflow-stepper">
            <SampleCaseModal
              open={sampleModalOpen}
              cases={demoCases}
              loading={demoCatalogLoading}
              busyCaseId={modalBusyId}
              onClose={() => setSampleModalOpen(false)}
              onLoadIntoPanels={(id) => {
                setSampleModalOpen(false);
                handleModeSwitch("sample");
                void handleLoadDemoCase(id, false);
              }}
              onRunDemo={(id) => void handleOneClickRunDemo(id)}
            />
            {[
              { step: "1. Choose Sample Patient (A–J)", done: Boolean(selectedDemoId) },
              { step: "2. Auto-Populate Modalities", done: Boolean(loadedDemoCase) },
              { step: "3. Execute Live AI Pipeline", done: submitting },
              { step: "4. Inspect Result, XAI & PDF", done: false },
            ].map((item) => (
              <div key={item.step} className={`stepper-chip ${item.done ? "is-done" : ""}`}>
                <span className="stepper-dot">{item.done ? "✓" : "•"}</span>
                <span>{item.step}</span>
              </div>
            ))}
          </nav>

          {demoCatalogLoading ? (
            <PageSkeleton cards={3} />
          ) : demoCatalogError ? (
            <RetryableError
              message={demoCatalogError}
              onRetry={loadDemoCatalog}
              technicalDetail="Check /demo/cases, /health, and backend connectivity."
            />
          ) : (
            <div>
              {/* Visual Sample Dataset Library */}
              <section aria-label="Sample Dataset Library" style={{ marginBottom: "1.35rem" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-end", flexWrap: "wrap", gap: "0.5rem", marginBottom: "0.85rem" }}>
                  <div>
                    <h2 className="card-h" style={{ margin: 0, fontSize: "1.18rem" }}>
                      Sample Dataset Library ({demoCases.length} Clinical Scenarios)
                    </h2>
                    <p className="card-sub" style={{ margin: "0.2rem 0 0 0" }}>
                      Compare benign screening, complete 4-modality staging, single-modality drop ablations, and multi-missing rescue.
                    </p>
                  </div>
                  {loadedDemoCase && (
                    <div style={{ display: "flex", gap: "0.45rem" }}>
                      <button type="button" className="btn btn-xs" onClick={handleLoadAnotherSample}>
                        Load Another Sample →
                      </button>
                      <button type="button" className="btn btn-xs" onClick={handleResetDemo}>
                        Reset Demo
                      </button>
                    </div>
                  )}
                </div>

                <div className="cases-card-grid">
                  {demoCases.map((dc) => {
                    const isLoaded = loadedDemoCase?.demo_case_id === dc.demo_case_id;
                    const isSelected = selectedDemoId === dc.demo_case_id;
                    return (
                      <article
                        key={dc.demo_case_id}
                        className="saas-card case-card"
                        style={{
                          border: isLoaded ? "2px solid #0f172a" : isSelected ? "1.5px solid #475569" : undefined,
                          background: isLoaded ? "#f8fafc" : "#ffffff",
                          display: "flex",
                          flexDirection: "column",
                          justifyContent: "space-between",
                        }}
                      >
                        <div>
                          <div style={{ display: "flex", justifyContent: "space-between", gap: "0.45rem", flexWrap: "wrap", marginBottom: "0.45rem" }}>
                            <span className="tech-pill" style={{ marginTop: 0, background: "#fef3c7", color: "#92400e", borderColor: "#fde68a" }}>
                              {dc.patient_tag} &bull; {dc.patient.demo_patient_id}
                            </span>
                            <span className="status-badge is-created">
                              {dc.available_modalities.length}/7 Present
                            </span>
                          </div>

                          <h3 style={{ margin: "0.25rem 0", fontSize: "0.97rem", fontWeight: 700, color: "#0f172a" }}>
                            {dc.title}
                          </h3>
                          <div style={{ fontSize: "0.78rem", color: "#1e3a8a", fontWeight: 600, marginBottom: "0.35rem" }}>
                            Capability: {dc.research_capability}
                          </div>
                          <p style={{ fontSize: "0.78rem", color: "#475569", margin: "0 0 0.65rem 0" }}>
                            {dc.description}
                          </p>

                          <div style={{ fontSize: "0.73rem", color: "#64748b", marginBottom: "0.35rem", fontWeight: 600 }}>
                            Available vs. Intentionally Missing:
                          </div>
                          <div style={{ display: "flex", flexWrap: "wrap", gap: "0.3rem", marginBottom: "0.85rem" }}>
                            {dc.available_modalities.map((m) => (
                              <span key={m} className="status-badge is-done">
                                ✓ {formatModalityLabel(m)}
                              </span>
                            ))}
                            {dc.missing_modalities.slice(0, 3).map((m) => (
                              <span
                                key={m}
                                className="status-badge"
                                style={{ background: "#f1f5f9", color: "#64748b", borderColor: "#e2e8f0" }}
                              >
                                ✕ {formatModalityLabel(m)}
                              </span>
                            ))}
                          </div>
                        </div>

                        <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
                          <button
                            type="button"
                            className="btn btn-xs"
                            style={{ flex: "1 1 120px" }}
                            disabled={loadingDemoCase || submitting}
                            onClick={() => void handleLoadDemoCase(dc.demo_case_id, false)}
                          >
                            {isLoaded ? "Loaded in Panels ✓" : "Load Into Panels"}
                          </button>
                          <button
                            type="button"
                            className="btn btn-navy btn-xs"
                            style={{ flex: "1 1 130px" }}
                            disabled={loadingDemoCase || submitting}
                            onClick={() => void handleLoadDemoCase(dc.demo_case_id, true)}
                          >
                            Load &amp; Run Live →
                          </button>
                        </div>
                      </article>
                    );
                  })}
                </div>
              </section>

              {/* Auto-Populated Demo Panels */}
              {loadedDemoCase ? (
                <section className="saas-card" aria-label="Auto-Populated Demo Modality Panels">
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "0.85rem", flexWrap: "wrap", marginBottom: "0.95rem" }}>
                    <div>
                      <span className="status-badge is-created" style={{ background: "#fef3c7", color: "#92400e", borderColor: "#fde68a" }}>
                        {loadedDemoCase.safety_label}
                      </span>
                      <h2 className="card-h" style={{ marginTop: "0.45rem", marginBottom: "0.2rem" }}>
                        Auto-Populated Workspace — {loadedDemoCase.patient_tag} ({loadedDemoCase.patient.demo_patient_id})
                      </h2>
                      <div style={{ fontSize: "0.84rem", color: "#334155" }}>
                        {loadedDemoCase.patient.clinical_profile} &bull; Age {loadedDemoCase.patient.age_years} &bull; Task: <strong>{loadedDemoCase.task_type.toUpperCase()}</strong> &bull;{" "}
                        <strong>{loadedDemoCase.ground_truth_label}</strong>
                      </div>
                    </div>

                    <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
                      <button type="button" className="btn" disabled={submitting || loadingDemoCase} onClick={handleLoadAnotherSample}>
                        Load Another Sample
                      </button>
                      <button type="button" className="btn" disabled={submitting || loadingDemoCase} onClick={handleResetDemo}>
                        Reset Demo
                      </button>
                      <button type="button" className="btn btn-navy" disabled={submitting || loadingDemoCase} onClick={() => void handleRunLoadedDemo()}>
                        {submitting ? "Running AI Pipeline..." : "Run Existing AI Pipeline →"}
                      </button>
                    </div>
                  </div>

                  <div className="section-overline">Populated Imaging Modalities</div>
                  <div className="grid-4" style={{ gap: "0.75rem", marginBottom: "1rem" }}>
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
                            <strong style={{ fontSize: "0.83rem" }}>{slot.title}</strong>
                            {f ? (
                              <button
                                type="button"
                                className="btn btn-xs"
                                onClick={() => setDemoFiles((prev) => ({ ...prev, [slot.key]: null }))}
                              >
                                Omit
                              </button>
                            ) : (
                              <span style={{ fontSize: "0.72rem", color: "#94a3b8" }}>Masked 0%</span>
                            )}
                          </div>
                          {f && b64Meta ? (
                            <div style={{ display: "flex", gap: "0.55rem", alignItems: "center" }}>
                              <img
                                src={`data:${b64Meta.content_type};base64,${b64Meta.base64_data}`}
                                alt={`${slot.title} sample`}
                                style={{ width: "48px", height: "48px", objectFit: "cover", borderRadius: "6px", border: "1px solid #e2e8f0" }}
                              />
                              <div style={{ fontSize: "0.74rem", color: "#475569", overflow: "hidden", textOverflow: "ellipsis" }}>
                                <div style={{ fontWeight: 600, color: "#0f172a" }}>{f.name}</div>
                                <div>{(f.size / 1024).toFixed(1)} KB</div>
                              </div>
                            </div>
                          ) : (
                            <div style={{ fontSize: "0.74rem", color: "#94a3b8" }}>
                              Intentionally absent (0.00% attention weight).
                            </div>
                          )}
                        </div>
                      );
                    })}
                  </div>

                  <div className="section-overline">Populated Clinical / Tabular / Genomic Modalities</div>
                  <div className="grid-3" style={{ gap: "0.75rem" }}>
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
                              <span style={{ fontSize: "0.72rem", color: "#94a3b8" }}>Masked 0%</span>
                            )}
                          </div>
                          <div style={{ fontSize: "0.74rem", color: val ? "#334155" : "#94a3b8" }}>
                            {val
                              ? `Auto-populated (${val.length} chars) — ready for SHAP`
                              : "Intentionally absent (0.00% attention weight)."}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </section>
              ) : (
                <div className="saas-card" style={{ textAlign: "center", padding: "2.2rem 1.5rem" }}>
                  <p className="card-sub" style={{ margin: "0 0 0.85rem 0" }}>
                    Click <strong>Load Into Panels</strong> to inspect auto-populated modalities before running, or <strong>Load &amp; Run Live →</strong> on any Patient A–G card above.
                  </p>
                  {demoCases.length > 0 && (
                    <button
                      type="button"
                      className="btn btn-navy"
                      onClick={() => void handleLoadDemoCase(demoCases[0].demo_case_id, false)}
                    >
                      Quick-Populate {demoCases[0].patient_tag}
                    </button>
                  )}
                </div>
              )}
            </div>
          )}
        </div>
      ) : (
        /* ==================== OPTION 1: UPLOAD YOUR OWN DATA ==================== */
        <div>
          <nav aria-label="Clinical analysis steps" className="workflow-stepper">
            {[
              { step: "1. Select Patient", done: Boolean(linkedCase || patientIdentifierInput.trim() || selectedExistingCaseId) },
              { step: "2. Choose Task", done: Boolean(taskType) },
              { step: "3. Upload Modalities", done: Object.values(imageFiles).some(Boolean) || Object.values(tabular).some((v) => v.trim().length > 0) },
              { step: "4. Review Input", done: Object.values(imageFiles).some(Boolean) || Object.values(tabular).some((v) => v.trim().length > 0) },
              { step: "5. Run AI Analysis", done: Boolean(result) },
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
                  Use Sample Case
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

                <div
                  style={{
                    marginTop: "0.85rem",
                    marginBottom: "0.65rem",
                    padding: "0.75rem 0.9rem",
                    borderRadius: "10px",
                    border: "1px solid #e2e8f0",
                    background: "#f8fafc",
                    fontSize: "0.79rem",
                    color: "#334155",
                  }}
                >
                  <div style={{ fontWeight: 700, color: "#0f172a", marginBottom: "0.25rem" }}>
                    Step 4 — Review Submission Summary
                  </div>
                  <div>
                    Patient/Case: <strong>{linkedCase ? linkedCase.patient_identifier : selectedExistingCaseId ? "Linked Case" : patientIdentifierInput.trim() || "Auto / Guest Session"}</strong> &bull; Task: <strong>{taskType}</strong>
                  </div>
                  <div style={{ marginTop: "0.18rem" }}>
                    Active Inputs:{" "}
                    <strong>
                      {Object.values(imageFiles).filter(Boolean).length + Object.values(tabular).filter((v) => v.trim().length > 0).length} / 7
                    </strong>{" "}
                    (remaining missing inputs masked safely to 0%)
                  </div>
                </div>

                <button
                  type="submit"
                  className="btn btn-navy"
                  style={{ width: "100%", padding: "0.78rem 1rem", marginTop: "0.2rem" }}
                  disabled={submitting}
                >
                  {submitting && <span className="spinner" aria-hidden="true" />}
                  {submitting ? "Running MammoSense Analysis..." : "Run Case Analysis"}
                </button>
              </form>
            </aside>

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
                    Explore 7-Patient Sample Library →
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
