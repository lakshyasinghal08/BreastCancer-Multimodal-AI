import { useCallback, useEffect, useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { PageSkeleton, RetryableError } from "../components/ErrorBoundary";
import { DemoPatientsPage } from "./DemoPatientsPage";
import { useToast } from "../hooks/useToast";
import {
  createCase,
  createPatient,
  deletePatient,
  getPatientDetails,
  listPatients,
} from "../services/api";
import type {
  PatientDetailResponse,
  PatientSummaryResponse,
  TaskType,
} from "../types";
import { formatPercent } from "../utils/formatters";
import { formatModalityLabel } from "../utils/validators";

export function PatientsPage() {
  const navigate = useNavigate();
  const { showToast } = useToast();
  const [libraryTab, setLibraryTab] = useState<"workspace" | "demo">("workspace");
  const [patients, setPatients] = useState<PatientSummaryResponse[]>([]);
  const [page, setPage] = useState(1);
  const pageSize = 10;
  const [selectedPatient, setSelectedPatient] = useState<PatientDetailResponse | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Add Patient Form
  const [showAddForm, setShowAddForm] = useState(false);
  const [newIdent, setNewIdent] = useState("");
  const [newNotes, setNewNotes] = useState("");
  const [creating, setCreating] = useState(false);

  // Inline Create Case for selected patient
  const [newCaseTask, setNewCaseTask] = useState<TaskType>("diagnosis");
  const [creatingCase, setCreatingCase] = useState(false);

  const loadPatients = useCallback(async (q?: string) => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const rows = await listPatients(q);
      setPatients(rows);
      setPage(1);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load patient records.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadPatients(searchQuery);
  }, [loadPatients, searchQuery]);

  const handleCreatePatient = async (e: FormEvent) => {
    e.preventDefault();
    if (newIdent.trim().length < 2) {
      setErrorMsg("Patient identifier must be at least 2 characters.");
      return;
    }
    setErrorMsg(null);
    setCreating(true);
    try {
      const created = await createPatient({
        patient_identifier: newIdent.trim(),
        notes: newNotes.trim() || undefined,
      });
      setNewIdent("");
      setNewNotes("");
      setShowAddForm(false);
      await loadPatients(searchQuery);
      const detail = await getPatientDetails(created.id);
      setSelectedPatient(detail);
      showToast(`Registered patient ${created.patient_identifier}.`, "success");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Could not register patient.");
    } finally {
      setCreating(false);
    }
  };

  const handleSelectPatient = async (patientId: string) => {
    setErrorMsg(null);
    try {
      const detail = await getPatientDetails(patientId);
      setSelectedPatient(detail);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load patient details.");
    }
  };

  const handleCreateCaseForPatient = async (patientId: string) => {
    setErrorMsg(null);
    setCreatingCase(true);
    try {
      const created = await createCase({
        patient_id: patientId,
        task_type: newCaseTask,
      });
      navigate(`/analyze?caseId=${encodeURIComponent(created.id)}`);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to create clinical case.");
    } finally {
      setCreatingCase(false);
    }
  };

  const handleDeletePatient = async (patientId: string) => {
    setErrorMsg(null);
    try {
      await deletePatient(patientId);
      if (selectedPatient?.id === patientId) {
        setSelectedPatient(null);
      }
      await loadPatients(searchQuery);
      showToast("Patient record deleted.", "info");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to delete patient.");
    }
  };

  return (
    <div>
      <div className="workspace-header">
        <div>
          <h1 style={{ margin: 0, fontSize: "1.7rem", fontWeight: 800, letterSpacing: "-0.025em" }}>
            Patient Registry
          </h1>
          <p className="card-sub" style={{ marginTop: "0.25rem", marginBottom: 0 }}>
            Manage de-identified patient records scoped to your clinical workspace or inspect the Read-Only Demo Library.
          </p>
        </div>
        <div style={{ display: "flex", gap: "0.55rem", alignItems: "center", flexWrap: "wrap" }}>
          <div className="tab-pill-bar" role="tablist" aria-label="Patient registry view">
            <button
              type="button"
              role="tab"
              aria-selected={libraryTab === "workspace"}
              className={`tab-pill ${libraryTab === "workspace" ? "is-active" : ""}`}
              onClick={() => setLibraryTab("workspace")}
            >
              My Workspace Patients
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={libraryTab === "demo"}
              className={`tab-pill ${libraryTab === "demo" ? "is-active" : ""}`}
              onClick={() => setLibraryTab("demo")}
            >
              Demo Patient Library (Read-Only)
            </button>
          </div>
          {libraryTab === "workspace" && (
            <button
              type="button"
              className="btn-primary-nav"
              onClick={() => setShowAddForm((prev) => !prev)}
            >
              {showAddForm ? "Close Form" : "+ Add Patient"}
            </button>
          )}
        </div>
      </div>

      {libraryTab === "demo" ? (
        <DemoPatientsPage />
      ) : (
        <>

      {errorMsg && <RetryableError message={errorMsg} onRetry={() => void loadPatients(searchQuery)} />}

      {showAddForm && (
        <div className="saas-card" style={{ marginBottom: "1.25rem", maxWidth: "640px" }}>
          <h2 className="card-h">Register De-Identified Patient</h2>
          <p className="card-sub">
            Patient identifiers must be unique within your clinician account. Raw PHI should never be entered.
          </p>
          <form onSubmit={(e) => void handleCreatePatient(e)}>
            <div className="form-group">
              <label htmlFor="pat-ident" className="form-label">
                Patient Identifier
              </label>
              <input
                id="pat-ident"
                type="text"
                className="input-field"
                placeholder="e.g., TCGA-E2-A158 or CLIN-2026-041"
                value={newIdent}
                onChange={(e) => setNewIdent(e.target.value)}
                required
              />
            </div>
            <div className="form-group">
              <label htmlFor="pat-notes" className="form-label">
                Clinical Referral Notes (Optional)
              </label>
              <textarea
                id="pat-notes"
                className="textarea-field"
                placeholder="Screening referral context or cohort reference..."
                value={newNotes}
                onChange={(e) => setNewNotes(e.target.value)}
              />
            </div>
            <button type="submit" className="btn-primary-nav" disabled={creating}>
              {creating ? "Saving Patient..." : "Save Patient Record"}
            </button>
          </form>
        </div>
      )}

      {/* Search Bar */}
      <div className="saas-card" style={{ marginBottom: "1.25rem", padding: "0.95rem 1.15rem" }}>
        <div className="filter-bar">
          <input
            type="search"
            className="input-field"
            style={{ maxWidth: "380px" }}
            placeholder="Search patients by identifier or notes..."
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            aria-label="Search patients"
          />
          <span style={{ fontSize: "0.82rem", color: "#64748b" }}>
            {patients.length} patient record{patients.length === 1 ? "" : "s"}
          </span>
        </div>
      </div>

      {loading && patients.length === 0 ? (
        <PageSkeleton cards={2} />
      ) : (
        <div className="patients-split-grid">
          <div className="saas-card">
            <h2 className="card-h">Patients ({patients.length})</h2>
            {patients.length === 0 ? (
              <div className="empty-state-box">
                <p style={{ margin: "0 0 0.75rem 0" }}>
                  No patients match your workspace query yet. Register a de-identified patient ID to track clinical workups.
                </p>
                <button
                  type="button"
                  className="btn btn-navy btn-xs"
                  onClick={() => setShowAddForm(true)}
                >
                  + Register First Patient
                </button>
              </div>
            ) : (
              <div className="table-scroll">
                <table className="saas-table">
                  <thead>
                    <tr>
                      <th>Patient ID</th>
                      <th>Cases</th>
                      <th>Registered</th>
                      <th>Actions</th>
                    </tr>
                  </thead>
                  <tbody>
                    {patients.slice((page - 1) * pageSize, page * pageSize).map((p) => (
                      <tr
                        key={p.id}
                        style={
                          selectedPatient?.id === p.id
                            ? { background: "#eff6ff" }
                            : undefined
                        }
                      >
                        <td>
                          <strong>{p.patient_identifier}</strong>
                          {p.notes && (
                            <div style={{ fontSize: "0.73rem", color: "#64748b", maxWidth: "200px", overflow: "hidden", textOverflow: "ellipsis" }}>
                              {p.notes}
                            </div>
                          )}
                        </td>
                        <td className="tabular-nums">{p.case_count}</td>
                        <td>{new Date(p.created_at).toLocaleDateString()}</td>
                        <td>
                          <div style={{ display: "flex", gap: "0.35rem" }}>
                            <button
                              type="button"
                              className="btn btn-xs"
                              onClick={() => void handleSelectPatient(p.id)}
                            >
                              View
                            </button>
                            <button
                              type="button"
                              className="btn btn-xs"
                              onClick={() => void handleDeletePatient(p.id)}
                            >
                              Delete
                            </button>
                          </div>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
            {patients.length > pageSize && (
              <div className="pagination-bar">
                <button type="button" className="btn btn-xs" disabled={page <= 1} onClick={() => setPage((p) => p - 1)}>
                  Previous
                </button>
                <span className="tabular-nums" style={{ fontSize: "0.8rem", color: "#64748b" }}>
                  Page {page} of {Math.max(1, Math.ceil(patients.length / pageSize))}
                </span>
                <button type="button" className="btn btn-xs" disabled={page >= Math.ceil(patients.length / pageSize)} onClick={() => setPage((p) => p + 1)}>
                  Next
                </button>
              </div>
            )}
          </div>

          <div className="saas-card">
            <h2 className="card-h">Patient Details &amp; Linked Cases</h2>
            {!selectedPatient ? (
              <div className="empty-state-box">
                Select a patient from the registry to inspect their clinical notes and diagnostic case history.
              </div>
            ) : (
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "1rem", flexWrap: "wrap", marginBottom: "1rem" }}>
                  <div>
                    <div style={{ fontSize: "1.15rem", fontWeight: 800 }}>
                      {selectedPatient.patient_identifier}
                    </div>
                    <div style={{ fontSize: "0.8rem", color: "#64748b" }}>
                      Internal ID: <code>{selectedPatient.id.slice(0, 12)}</code> &bull; Added{" "}
                      {new Date(selectedPatient.created_at).toLocaleString()}
                    </div>
                    {selectedPatient.notes && (
                      <p style={{ margin: "0.5rem 0 0", fontSize: "0.85rem", color: "#334155" }}>
                        {selectedPatient.notes}
                      </p>
                    )}
                  </div>
                </div>

                {/* Quick New Case Box */}
                <div
                  style={{
                    padding: "0.85rem 1rem",
                    background: "#f8fafc",
                    border: "1px solid #e2e8f0",
                    borderRadius: "10px",
                    marginBottom: "1rem",
                  }}
                >
                  <div className="section-overline" style={{ marginTop: 0 }}>
                    Start New Case for {selectedPatient.patient_identifier}
                  </div>
                  <div style={{ display: "flex", gap: "0.6rem", flexWrap: "wrap", alignItems: "center" }}>
                    <select
                      className="select-field"
                      style={{ flex: "1 1 200px", marginBottom: 0 }}
                      value={newCaseTask}
                      onChange={(e) => setNewCaseTask(e.target.value as TaskType)}
                      aria-label="Task type for new case"
                    >
                      <option value="diagnosis">Malignancy Screening (Benign vs. Malignant)</option>
                      <option value="t_stage">Tumor Staging (T1 vs. T2+)</option>
                      <option value="survival">Follow-Up Survival Risk</option>
                    </select>
                    <button
                      type="button"
                      className="btn-primary-nav"
                      disabled={creatingCase}
                      onClick={() => void handleCreateCaseForPatient(selectedPatient.id)}
                    >
                      {creatingCase ? "Creating..." : "Create Case & Upload →"}
                    </button>
                  </div>
                </div>

                <h3 style={{ fontSize: "0.92rem", fontWeight: 700, marginBottom: "0.6rem" }}>
                  Cases ({selectedPatient.cases.length})
                </h3>
                {selectedPatient.cases.length === 0 ? (
                  <div className="empty-state-box">No clinical cases created for this patient yet.</div>
                ) : (
                  <div style={{ display: "flex", flexDirection: "column", gap: "0.65rem" }}>
                    {selectedPatient.cases.map((c) => (
                      <div
                        key={c.id}
                        style={{
                          padding: "0.85rem",
                          border: "1px solid #e2e8f0",
                          borderRadius: "10px",
                          display: "flex",
                          justifyContent: "space-between",
                          alignItems: "center",
                          gap: "0.75rem",
                          flexWrap: "wrap",
                        }}
                      >
                        <div>
                          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
                            <span className={`status-badge ${c.status === "analyzed" || c.status === "reviewed" ? "is-done" : "is-created"}`}>
                              {c.status}
                            </span>
                            <strong style={{ fontSize: "0.88rem" }}>{c.task_type}</strong>
                          </div>
                          <div style={{ fontSize: "0.78rem", color: "#64748b", marginTop: "0.25rem" }}>
                            Modalities:{" "}
                            {c.available_modalities.length
                              ? c.available_modalities.map(formatModalityLabel).join(", ")
                              : "Awaiting upload"}
                          </div>
                          {c.latest_prediction && (
                            <div style={{ fontSize: "0.8rem", marginTop: "0.2rem" }}>
                              Result: <strong>{c.latest_prediction}</strong> ({formatPercent(c.latest_confidence)})
                            </div>
                          )}
                        </div>
                        <div style={{ display: "flex", gap: "0.4rem" }}>
                          <Link to={`/analyze?caseId=${encodeURIComponent(c.id)}`} className="btn btn-xs">
                            Analyze
                          </Link>
                          {c.latest_report_id && (
                            <Link to={`/results/${encodeURIComponent(c.latest_report_id)}`} className="btn btn-xs">
                              View Result
                            </Link>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      )}
        </>
      )}
    </div>
  );
}
