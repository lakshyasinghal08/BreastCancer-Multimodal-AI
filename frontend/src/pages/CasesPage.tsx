import { useCallback, useEffect, useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { PageSkeleton, RetryableError } from "../components/ErrorBoundary";
import { CollaborationPanel } from "../features/collaboration/CollaborationPanel";
import { CaseWorkflowPanel } from "../features/workflow/CaseWorkflowPanel";
import { useToast } from "../hooks/useToast";
import {
  createCase,
  deleteCase,
  getCaseDetails,
  listCases,
  listPatients,
  updateCase,
} from "../services/api";
import type {
  CaseDetailResponse,
  CaseStatus,
  CaseSummaryResponse,
  PatientSummaryResponse,
  TaskType,
} from "../types";
import { formatPercent } from "../utils/formatters";
import { formatModalityLabel } from "../utils/validators";

export function CasesPage() {
  const navigate = useNavigate();
  const { showToast } = useToast();
  const [cases, setCases] = useState<CaseSummaryResponse[]>([]);
  const [patients, setPatients] = useState<PatientSummaryResponse[]>([]);
  const [selectedCase, setSelectedCase] = useState<CaseDetailResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Filters
  const [search, setSearch] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [taskFilter, setTaskFilter] = useState("");

  // New Case Modal/Panel
  const [showNewForm, setShowNewForm] = useState(false);
  const [selectedPatientId, setSelectedPatientId] = useState("");
  const [manualPatientIdent, setManualPatientIdent] = useState("");
  const [newTaskType, setNewTaskType] = useState<TaskType>("diagnosis");
  const [newNotes, setNewNotes] = useState("");
  const [creating, setCreating] = useState(false);

  const loadData = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const [caseRows, patientRows] = await Promise.all([
        listCases({ search, status: statusFilter, task_type: taskFilter }),
        listPatients(),
      ]);
      setCases(caseRows);
      setPatients(patientRows);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load clinical cases.");
    } finally {
      setLoading(false);
    }
  }, [search, statusFilter, taskFilter]);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const handleCreateCase = async (e: FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    if (!selectedPatientId && manualPatientIdent.trim().length < 2) {
      setErrorMsg("Select an existing patient or enter a new patient identifier.");
      return;
    }
    setCreating(true);
    try {
      const created = await createCase({
        patient_id: selectedPatientId || undefined,
        patient_identifier: !selectedPatientId ? manualPatientIdent.trim() : undefined,
        task_type: newTaskType,
        notes: newNotes.trim() || undefined,
      });
      setShowNewForm(false);
      setManualPatientIdent("");
      setNewNotes("");
      navigate(`/analyze?caseId=${encodeURIComponent(created.id)}`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to create clinical case.");
    } finally {
      setCreating(false);
    }
  };

  const handleInspectCase = async (caseId: string) => {
    setErrorMsg(null);
    try {
      const detail = await getCaseDetails(caseId);
      setSelectedCase(detail);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not load case details.");
    }
  };

  const handleStatusChange = async (caseId: string, nextStatus: CaseStatus) => {
    setErrorMsg(null);
    try {
      const updated = await updateCase(caseId, { status: nextStatus });
      if (selectedCase?.id === caseId) {
        setSelectedCase(updated);
      }
      await loadData();
      showToast(`Case status updated to "${nextStatus}".`, "success");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not update case status.");
    }
  };

  const handleDelete = async (caseId: string) => {
    setErrorMsg(null);
    try {
      await deleteCase(caseId);
      if (selectedCase?.id === caseId) setSelectedCase(null);
      await loadData();
      showToast("Clinical case deleted.", "info");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not delete case.");
    }
  };

  return (
    <div>
      <div className="workspace-header">
        <div>
          <h1 style={{ margin: 0, fontSize: "1.7rem", fontWeight: 800, letterSpacing: "-0.025em" }}>
            Clinical Cases Dashboard
          </h1>
          <p className="card-sub" style={{ marginTop: "0.25rem", marginBottom: 0 }}>
            Track active diagnostic workups from initial case intake through modality upload, AI analysis, and clinician review.
          </p>
        </div>
        <button
          type="button"
          className="btn-primary-nav"
          onClick={() => setShowNewForm((prev) => !prev)}
        >
          {showNewForm ? "Close Form" : "+ New Clinical Case"}
        </button>
      </div>

      {errorMsg && <RetryableError message={errorMsg} onRetry={() => void loadData()} />}

      {showNewForm && (
        <div className="saas-card" style={{ marginBottom: "1.25rem", maxWidth: "680px" }}>
          <h2 className="card-h">Create New Clinical Case</h2>
          <p className="card-sub">
            Attach a case to an existing registered patient or register a new de-identified patient identifier simultaneously.
          </p>
          <form onSubmit={(e) => void handleCreateCase(e)}>
            <div className="form-group">
              <label htmlFor="case-patient-select" className="form-label">
                Existing Patient (Optional)
              </label>
              <select
                id="case-patient-select"
                className="select-field"
                value={selectedPatientId}
                onChange={(e) => setSelectedPatientId(e.target.value)}
              >
                <option value="">-- Create / use new Patient Identifier below --</option>
                {patients.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.patient_identifier} ({p.case_count} cases)
                  </option>
                ))}
              </select>
            </div>

            {!selectedPatientId && (
              <div className="form-group">
                <label htmlFor="case-patient-ident" className="form-label">
                  New De-Identified Patient Identifier
                </label>
                <input
                  id="case-patient-ident"
                  type="text"
                  className="input-field"
                  placeholder="e.g., TCGA-B6-A0IK"
                  value={manualPatientIdent}
                  onChange={(e) => setManualPatientIdent(e.target.value)}
                  required
                />
              </div>
            )}

            <div className="form-group">
              <label htmlFor="case-task" className="form-label">
                Clinical Task
              </label>
              <select
                id="case-task"
                className="select-field"
                value={newTaskType}
                onChange={(e) => setNewTaskType(e.target.value as TaskType)}
              >
                <option value="diagnosis">Malignancy Screening (Benign vs. Malignant)</option>
                <option value="t_stage">Tumor Staging (Pathologic T1 vs. T2+)</option>
                <option value="survival">Follow-Up Survival Risk</option>
              </select>
            </div>

            <div className="form-group">
              <label htmlFor="case-notes" className="form-label">
                Case Notes (Optional)
              </label>
              <textarea
                id="case-notes"
                className="textarea-field"
                placeholder="Clinical indication or imaging workup summary..."
                value={newNotes}
                onChange={(e) => setNewNotes(e.target.value)}
              />
            </div>

            <button type="submit" className="btn-primary-nav" disabled={creating}>
              {creating ? "Creating Case..." : "Create Case & Proceed to Upload →"}
            </button>
          </form>
        </div>
      )}

      {/* Search & Filters */}
      <div className="saas-card" style={{ marginBottom: "1.25rem", padding: "0.95rem 1.15rem" }}>
        <div className="filter-bar">
          <input
            type="search"
            className="input-field"
            style={{ flex: "1 1 240px", maxWidth: "340px" }}
            placeholder="Search by patient ID, case ID, or notes..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
          <select
            className="select-field"
            style={{ width: "auto", minWidth: "160px", marginBottom: 0 }}
            value={statusFilter}
            onChange={(e) => setStatusFilter(e.target.value)}
            aria-label="Filter by status"
          >
            <option value="">All Statuses</option>
            <option value="created">Created</option>
            <option value="analyzed">Analyzed</option>
            <option value="reviewed">Reviewed</option>
            <option value="archived">Archived</option>
          </select>
          <select
            className="select-field"
            style={{ width: "auto", minWidth: "160px", marginBottom: 0 }}
            value={taskFilter}
            onChange={(e) => setTaskFilter(e.target.value)}
            aria-label="Filter by clinical task"
          >
            <option value="">All Tasks</option>
            <option value="diagnosis">Diagnosis</option>
            <option value="t_stage">T-Stage</option>
            <option value="survival">Survival</option>
          </select>
        </div>
      </div>

      {loading && cases.length === 0 ? (
        <PageSkeleton cards={3} />
      ) : cases.length === 0 ? (
        <div className="saas-card">
          <div className="empty-state-box">
            <p style={{ margin: "0 0 0.75rem 0" }}>
              No clinical cases found matching these filters. Create a case to attach multimodal scans and run inference.
            </p>
            <div style={{ display: "flex", gap: "0.5rem", justifyContent: "center", flexWrap: "wrap" }}>
              <button type="button" className="btn btn-navy btn-xs" onClick={() => setShowNewForm(true)}>
                + Create First Case
              </button>
              <Link to="/analyze?mode=sample" className="btn btn-xs">
                Try Sample Case
              </Link>
            </div>
          </div>
        </div>
      ) : (
        <div className="cases-card-grid">
          {cases.map((c) => (
            <article key={c.id} className="saas-card case-card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "0.75rem" }}>
                <div>
                  <div style={{ fontSize: "1.02rem", fontWeight: 800, color: "#0f172a" }}>
                    {c.patient_identifier}
                  </div>
                  <div style={{ fontSize: "0.76rem", color: "#64748b" }}>
                    Case #{c.id.slice(0, 8)} &bull; {c.task_type}
                  </div>
                </div>
                <span
                  className={`status-badge ${
                    c.status === "analyzed" || c.status === "reviewed"
                      ? "is-done"
                      : "is-created"
                  }`}
                >
                  {c.status}
                </span>
              </div>

              <div style={{ marginTop: "0.75rem", fontSize: "0.82rem", color: "#334155" }}>
                <div>
                  <strong>Modalities:</strong>{" "}
                  {c.available_modalities.length
                    ? c.available_modalities.map(formatModalityLabel).join(", ")
                    : "Pending upload"}
                </div>
                {c.latest_prediction ? (
                  <div style={{ marginTop: "0.3rem" }}>
                    <strong>Latest Prediction:</strong> {c.latest_prediction} (
                    {formatPercent(c.latest_confidence)})
                  </div>
                ) : (
                  <div style={{ marginTop: "0.3rem", color: "#64748b" }}>
                    No AI analysis run attached yet.
                  </div>
                )}
              </div>

              <div style={{ marginTop: "0.95rem", display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
                <Link
                  to={`/analyze?caseId=${encodeURIComponent(c.id)}`}
                  className="btn-primary-nav"
                  style={{ padding: "0.38rem 0.72rem", fontSize: "0.78rem" }}
                >
                  {c.report_count > 0 ? "Re-Analyze" : "Upload & Analyze"}
                </Link>
                {c.latest_report_id && (
                  <Link
                    to={`/results/${encodeURIComponent(c.latest_report_id)}`}
                    className="btn btn-xs"
                  >
                    View Report
                  </Link>
                )}
                <button
                  type="button"
                  className="btn btn-xs"
                  onClick={() => void handleInspectCase(c.id)}
                >
                  Details
                </button>
                <button
                  type="button"
                  className="btn btn-xs"
                  onClick={() => void handleDelete(c.id)}
                >
                  Delete
                </button>
              </div>
            </article>
          ))}
        </div>
      )}

      {selectedCase && (
        <div className="saas-card" style={{ marginTop: "1.35rem" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem" }}>
            <div>
              <h2 className="card-h" style={{ marginBottom: "0.2rem" }}>
                Case Details — {selectedCase.patient_identifier}
              </h2>
              <div style={{ fontSize: "0.8rem", color: "#64748b" }}>
                Case ID: <code>{selectedCase.id}</code> &bull; Created{" "}
                {new Date(selectedCase.created_at).toLocaleString()}
              </div>
            </div>
            <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
              {selectedCase.status === "analyzed" && (
                <button
                  type="button"
                  className="btn btn-xs"
                  onClick={() => void handleStatusChange(selectedCase.id, "reviewed")}
                >
                  Mark Reviewed
                </button>
              )}
              {selectedCase.status !== "archived" && (
                <button
                  type="button"
                  className="btn btn-xs"
                  onClick={() => void handleStatusChange(selectedCase.id, "archived")}
                >
                  Archive
                </button>
              )}
              <button type="button" className="btn btn-xs" onClick={() => setSelectedCase(null)}>
                Close
              </button>
            </div>
          </div>

          {selectedCase.notes && (
            <p style={{ fontSize: "0.86rem", color: "#334155", marginTop: "0.7rem" }}>
              {selectedCase.notes}
            </p>
          )}

          <h3 style={{ fontSize: "0.94rem", marginTop: "1rem", marginBottom: "0.55rem" }}>
            Diagnostic Reports ({selectedCase.reports.length})
          </h3>
          {selectedCase.reports.length === 0 ? (
            <div className="empty-state-box">No diagnostic reports saved under this case yet.</div>
          ) : (
            <div className="table-scroll">
              <table className="saas-table">
                <thead>
                  <tr>
                    <th>Prediction</th>
                    <th>Confidence</th>
                    <th>Uncertainty (σ)</th>
                    <th>Triage Tier</th>
                    <th>Used</th>
                    <th>Missing</th>
                    <th>Timestamp</th>
                    <th>Open</th>
                  </tr>
                </thead>
                <tbody>
                  {selectedCase.reports.map((rep) => (
                    <tr key={rep.id}>
                      <td><strong>{rep.prediction}</strong></td>
                      <td className="tabular-nums">{formatPercent(rep.confidence)}</td>
                      <td className="tabular-nums">{rep.uncertainty.toFixed(4)}</td>
                      <td>{rep.triage_tier}</td>
                      <td>{rep.modalities_used.map(formatModalityLabel).join(", ")}</td>
                      <td>{rep.missing_modalities.map(formatModalityLabel).join(", ") || "None"}</td>
                      <td>{new Date(rep.created_at).toLocaleString()}</td>
                      <td>
                        <Link to={`/results/${encodeURIComponent(rep.id)}`} className="btn btn-xs">
                          Result →
                        </Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          <CaseWorkflowPanel
            caseDetail={selectedCase}
            onCaseUpdated={() => {
              void handleInspectCase(selectedCase.id);
              void loadData();
            }}
          />
          <CollaborationPanel caseId={selectedCase.id} />
        </div>
      )}
    </div>
  );
}
