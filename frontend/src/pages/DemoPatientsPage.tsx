import { useCallback, useEffect, useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { ClinicalSafetyBanner } from "../components/ClinicalSafetyBanner";
import { PageSkeleton, RetryableError } from "../components/ErrorBoundary";
import { useToast } from "../hooks/useToast";
import {
  downloadDemoReportPdfById,
  fetchDemoCase,
  fetchDemoCases,
  runDemoCase,
} from "../services/api";
import type { DemoCaseListItem } from "../types";
import { saveDemoSession } from "../utils/demoSession";
import { formatModalityLabel } from "../utils/validators";

export function DemoPatientsPage() {
  const navigate = useNavigate();
  const { showToast } = useToast();

  const [cases, setCases] = useState<DemoCaseListItem[]>([]);
  const [banner, setBanner] = useState("Synthetic Demo Data - Not For Clinical Use");
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [search, setSearch] = useState("");
  const [taskFilter, setTaskFilter] = useState<"all" | "diagnosis" | "t_stage">("all");
  const [previewCaseId, setPreviewCaseId] = useState<string | null>(null);
  const [busyAction, setBusyAction] = useState<string | null>(null);

  const loadLibrary = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const resp = await fetchDemoCases();
      setCases(resp.cases);
      setBanner(resp.safety_banner);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load Demo Patient Library.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadLibrary();
  }, [loadLibrary]);

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return cases.filter((c) => {
      if (taskFilter !== "all" && c.task_type !== taskFilter) return false;
      if (!q) return true;
      return [
        c.patient_tag,
        c.title,
        c.subtitle,
        c.description,
        c.prediction_type ?? "",
        c.difficulty ?? "",
        c.research_capability,
        c.patient.demo_patient_id,
        c.patient.display_name,
        c.patient.clinical_profile,
        ...c.available_modalities,
      ]
        .join(" ")
        .toLowerCase()
        .includes(q);
    });
  }, [cases, search, taskFilter]);

  const handleOpenDemoView = async (
    dc: DemoCaseListItem,
    target: "report" | "explainability"
  ) => {
    setBusyAction(`${target}:${dc.demo_case_id}`);
    try {
      const [payload, runRes] = await Promise.all([
        fetchDemoCase(dc.demo_case_id),
        runDemoCase(dc.demo_case_id),
      ]);
      const sessionObj = {
        demoCase: payload,
        result: runRes.result,
        generatedAt: runRes.generated_at,
      };
      saveDemoSession(sessionObj);
      navigate(
        target === "explainability"
          ? `/explainability/demo?demoCase=${encodeURIComponent(dc.demo_case_id)}`
          : `/results/demo?demoCase=${encodeURIComponent(dc.demo_case_id)}`,
        { state: { demoSession: sessionObj } }
      );
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Failed to execute demo case.", "error");
    } finally {
      setBusyAction(null);
    }
  };

  const handleDownloadPdf = async (dc: DemoCaseListItem) => {
    setBusyAction(`pdf:${dc.demo_case_id}`);
    try {
      await downloadDemoReportPdfById(dc.demo_case_id, dc.patient.demo_patient_id);
      showToast(`Downloaded demo PDF for ${dc.patient.demo_patient_id}.`, "success");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Failed to export demo PDF.", "error");
    } finally {
      setBusyAction(null);
    }
  };

  if (loading) return <PageSkeleton cards={4} />;

  return (
    <div>
      <div className="workspace-header">
        <div>
          <span
            className="status-badge is-created"
            style={{ background: "#fef3c7", color: "#92400e", borderColor: "#fde68a", marginBottom: "0.4rem" }}
          >
            Public Evaluation Library &bull; Read-Only
          </span>
          <h1 style={{ margin: 0, fontSize: "1.7rem", fontWeight: 800, letterSpacing: "-0.025em" }}>
            Demo Patient Library ({cases.length} Curated Scenarios)
          </h1>
          <p className="card-sub" style={{ marginTop: "0.25rem", marginBottom: 0 }}>
            Inspect controlled synthetic patient profiles backed by real held-out test records—with zero uploads and zero database writes.
          </p>
        </div>
        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
          <Link to="/analyze?mode=sample" className="btn">
            Open Interactive Analyzer →
          </Link>
          <Link to="/research" className="btn btn-navy">
            Research Benchmarks →
          </Link>
        </div>
      </div>

      <ClinicalSafetyBanner compact />

      <div
        style={{
          marginBottom: "1rem",
          padding: "0.75rem 1rem",
          background: "#fffbeb",
          border: "1px solid #fcd34d",
          borderRadius: "10px",
          fontSize: "0.84rem",
          color: "#92400e",
        }}
      >
        <strong>{banner}:</strong> All records below are protected read-only demonstration scenarios (cannot be edited or deleted) mapped strictly to real held-out inputs.
      </div>

      {errorMsg && <RetryableError message={errorMsg} onRetry={() => void loadLibrary()} />}

      <div className="saas-card" style={{ marginBottom: "1.2rem", padding: "0.95rem 1.1rem" }}>
        <div className="filter-bar" style={{ justifyContent: "space-between" }}>
          <input
            type="search"
            className="input-field"
            style={{ flex: "1 1 280px", maxWidth: "420px", marginBottom: 0 }}
            placeholder="Search Patient A–J, MRI, ultrasound, genomic, T-stage..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            aria-label="Search demo patients"
          />
          <div className="tab-pill-bar" role="group" aria-label="Filter demo library by clinical task">
            {(
              [
                ["all", "All Tasks"],
                ["diagnosis", "Screening Diagnosis"],
                ["t_stage", "TCGA Staging"],
              ] as const
            ).map(([val, lbl]) => (
              <button
                key={val}
                type="button"
                className={`tab-pill ${taskFilter === val ? "is-active" : ""}`}
                onClick={() => setTaskFilter(val)}
              >
                {lbl}
              </button>
            ))}
          </div>
          <span style={{ fontSize: "0.82rem", color: "#64748b" }}>
            Showing {filtered.length} of {cases.length}
          </span>
        </div>
      </div>

      <div className="cases-card-grid">
        {filtered.map((dc) => {
          const isPreview = previewCaseId === dc.demo_case_id;
          return (
            <article
              key={dc.demo_case_id}
              className="saas-card"
              style={{ display: "flex", flexDirection: "column", justifyContent: "space-between", gap: "0.75rem" }}
            >
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", flexWrap: "wrap", gap: "0.35rem", marginBottom: "0.45rem" }}>
                  <div style={{ display: "flex", gap: "0.3rem", flexWrap: "wrap" }}>
                    <span className="status-badge" style={{ background: "#fef3c7", color: "#92400e", borderColor: "#fde68a" }}>
                      Demo
                    </span>
                    <span className="status-badge is-created">
                      Read Only
                    </span>
                    <span className="status-badge">
                      {dc.difficulty ?? "Standard"}
                    </span>
                  </div>
                  <span style={{ fontSize: "0.74rem", fontWeight: 700, color: "#475569" }}>
                    {dc.patient.demo_patient_id}
                  </span>
                </div>

                <h2 style={{ margin: "0.2rem 0", fontSize: "1.02rem", fontWeight: 700, color: "#0f172a" }}>
                  {dc.title}
                </h2>
                <div style={{ fontSize: "0.78rem", color: "#0369a1", fontWeight: 600, marginBottom: "0.35rem" }}>
                  Task: {dc.task_type.toUpperCase()} &bull; {dc.prediction_type ?? dc.research_capability}
                </div>
                <p style={{ fontSize: "0.81rem", color: "#475569", margin: "0 0 0.55rem 0" }}>
                  {dc.clinical_summary || dc.description}
                </p>

                <div style={{ display: "flex", flexWrap: "wrap", gap: "0.28rem", marginBottom: "0.45rem" }}>
                  {dc.available_modalities.map((m) => (
                    <span key={m} className="status-badge is-done">
                      ✓ {formatModalityLabel(m)}
                    </span>
                  ))}
                  {dc.missing_modalities.map((m) => (
                    <span
                      key={m}
                      className="status-badge"
                      style={{ background: "#f8fafc", color: "#94a3b8", borderColor: "#e2e8f0" }}
                    >
                      0% {formatModalityLabel(m)}
                    </span>
                  ))}
                </div>

                {isPreview && (
                  <div
                    style={{
                      marginTop: "0.5rem",
                      padding: "0.7rem",
                      background: "#f8fafc",
                      borderRadius: "8px",
                      border: "1px solid #e2e8f0",
                      fontSize: "0.76rem",
                      color: "#334155",
                    }}
                  >
                    <div>
                      <strong>Demographics:</strong> Age {dc.patient.age_years} &bull; {dc.patient.gender ?? "Female"}
                    </div>
                    <div style={{ marginTop: "0.2rem" }}>
                      <strong>Clinical Profile:</strong> {dc.patient.clinical_profile}
                    </div>
                    {dc.patient.clinical_notes && (
                      <div style={{ marginTop: "0.2rem" }}>
                        <strong>Notes:</strong> {dc.patient.clinical_notes}
                      </div>
                    )}
                    <div style={{ marginTop: "0.2rem" }}>
                      <strong>Research Focus:</strong> {dc.research_capability} — {dc.expected_highlights}
                    </div>
                  </div>
                )}
              </div>

              <div style={{ display: "flex", gap: "0.4rem", flexWrap: "wrap" }}>
                <button
                  type="button"
                  className="btn btn-xs"
                  onClick={() => setPreviewCaseId(isPreview ? null : dc.demo_case_id)}
                >
                  {isPreview ? "Hide Preview" : "Preview"}
                </button>
                <button
                  type="button"
                  className="btn btn-navy btn-xs"
                  disabled={Boolean(busyAction)}
                  onClick={() => void handleOpenDemoView(dc, "report")}
                >
                  {busyAction === `report:${dc.demo_case_id}` ? "Running..." : "View Report →"}
                </button>
                <button
                  type="button"
                  className="btn btn-xs"
                  disabled={Boolean(busyAction)}
                  onClick={() => void handleOpenDemoView(dc, "explainability")}
                >
                  {busyAction === `explainability:${dc.demo_case_id}` ? "Loading..." : "View Explainability"}
                </button>
                <button
                  type="button"
                  className="btn btn-xs"
                  disabled={Boolean(busyAction)}
                  onClick={() => void handleDownloadPdf(dc)}
                >
                  {busyAction === `pdf:${dc.demo_case_id}` ? "Exporting..." : "Demo PDF"}
                </button>
              </div>
            </article>
          );
        })}
      </div>
    </div>
  );
}
