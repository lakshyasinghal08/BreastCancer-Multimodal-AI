import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { PageSkeleton, RetryableError } from "../components/ErrorBoundary";
import { useAuth } from "../hooks/useAuth";
import { listCases, listPatients, listReports } from "../services/api";
import type {
  CaseSummaryResponse,
  DiagnosticReportSummary,
  PatientSummaryResponse,
} from "../types";
import { formatPercent } from "../utils/formatters";
import { formatModalityLabel } from "../utils/validators";

export function WorkspacePage() {
  const { user, logout } = useAuth();
  const [patients, setPatients] = useState<PatientSummaryResponse[]>([]);
  const [cases, setCases] = useState<CaseSummaryResponse[]>([]);
  const [reports, setReports] = useState<DiagnosticReportSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadOverview = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const [pRows, cRows, rRows] = await Promise.all([
        listPatients(),
        listCases(),
        listReports(),
      ]);
      setPatients(pRows);
      setCases(cRows);
      setReports(rRows);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load clinical dashboard.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadOverview();
  }, [loadOverview]);

  if (loading && patients.length === 0 && cases.length === 0 && reports.length === 0) {
    return <PageSkeleton cards={3} />;
  }

  return (
    <div>
      <div className="workspace-header">
        <div>
          <div className="hero-pill" style={{ marginBottom: "0.45rem" }}>
            Role: {user?.role?.toUpperCase()}
          </div>
          <h1 style={{ margin: 0, fontSize: "1.7rem", fontWeight: 800, letterSpacing: "-0.025em" }}>
            Clinical SaaS Dashboard
          </h1>
          <p className="card-sub" style={{ marginTop: "0.25rem", marginBottom: 0 }}>
            Welcome back, <strong>{user?.name}</strong>. Follow the clinical workflow: Patient &rarr; Case &rarr; Modality Upload &rarr; Explainable Report.
          </p>
        </div>

        <div style={{ display: "flex", gap: "0.55rem", flexWrap: "wrap" }}>
          <Link to="/patients" className="btn">
            Patients ({patients.length})
          </Link>
          <Link to="/cases" className="btn">
            Cases ({cases.length})
          </Link>
          <Link to="/analyze" className="btn-primary-nav">
            + Start Analysis →
          </Link>
        </div>
      </div>

      {errorMsg && <RetryableError message={errorMsg} onRetry={() => void loadOverview()} />}

      {/* Strictly Real Database Counts (starts at 0 until real user creation) */}
      <div className="workspace-stats-grid">
        <div className="saas-card stat-mini-card">
          <div className="stat-mini-label">Registered Patients</div>
          <div className="stat-mini-value tabular-nums">{patients.length}</div>
        </div>
        <div className="saas-card stat-mini-card">
          <div className="stat-mini-label">Clinical Cases</div>
          <div className="stat-mini-value tabular-nums">{cases.length}</div>
        </div>
        <div className="saas-card stat-mini-card">
          <div className="stat-mini-label">Analyzed / Reviewed</div>
          <div className="stat-mini-value tabular-nums">
            {cases.filter((c) => c.status === "analyzed" || c.status === "reviewed").length}
          </div>
        </div>
        <div className="saas-card stat-mini-card">
          <div className="stat-mini-label">Saved Reports</div>
          <div className="stat-mini-value tabular-nums">{reports.length}</div>
        </div>
      </div>

      {/* Quick Workflow Cards */}
      <div className="workspace-stats-grid" style={{ marginBottom: "1.35rem" }}>
        <Link to="/patients" className="saas-card" style={{ padding: "1.1rem" }}>
          <div style={{ fontWeight: 700, fontSize: "0.95rem" }}>1. Manage Patients</div>
          <div style={{ fontSize: "0.82rem", color: "#64748b", marginTop: "0.25rem" }}>
            Register unique de-identified patient records and inspect case timelines.
          </div>
        </Link>
        <Link to="/cases" className="saas-card" style={{ padding: "1.1rem" }}>
          <div style={{ fontWeight: 700, fontSize: "0.95rem" }}>2. Manage Clinical Cases</div>
          <div style={{ fontSize: "0.82rem", color: "#64748b", marginTop: "0.25rem" }}>
            Create tasks, filter status, and advance cases through clinician review.
          </div>
        </Link>
        <Link to="/analyze" className="saas-card" style={{ padding: "1.1rem" }}>
          <div style={{ fontWeight: 700, fontSize: "0.95rem" }}>3. Upload &amp; Run AI</div>
          <div style={{ fontSize: "0.82rem", color: "#64748b", marginTop: "0.25rem" }}>
            Submit any 1–7 scans or lab records with live Grad-CAM &amp; SHAP XAI.
          </div>
        </Link>
        <Link to="/reports" className="saas-card" style={{ padding: "1.1rem" }}>
          <div style={{ fontWeight: 700, fontSize: "0.95rem" }}>4. Inspect Saved Reports</div>
          <div style={{ fontSize: "0.82rem", color: "#64748b", marginTop: "0.25rem" }}>
            Search past reports, check triage tiers, and re-open clinical evidence.
          </div>
        </Link>
      </div>

      {/* Recent Cases + Recent Reports */}
      <div className="patients-split-grid">
        <div className="saas-card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.65rem" }}>
            <h2 className="card-h" style={{ margin: 0 }}>Recent Cases</h2>
            <Link to="/cases" className="text-link-strong" style={{ fontSize: "0.82rem" }}>
              View all →
            </Link>
          </div>
          {cases.length === 0 ? (
            <div className="empty-state-box">No clinical cases yet.</div>
          ) : (
            <div className="table-scroll">
              <table className="saas-table">
                <thead>
                  <tr>
                    <th>Patient</th>
                    <th>Task</th>
                    <th>Status</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {cases.slice(0, 5).map((c) => (
                    <tr key={c.id}>
                      <td><strong>{c.patient_identifier}</strong></td>
                      <td>{c.task_type}</td>
                      <td>
                        <span className={`status-badge ${c.status === "analyzed" || c.status === "reviewed" ? "is-done" : "is-created"}`}>
                          {c.status}
                        </span>
                      </td>
                      <td>
                        <Link to={`/analyze?caseId=${encodeURIComponent(c.id)}`} className="btn btn-xs">
                          Analyze
                        </Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="saas-card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.65rem" }}>
            <h2 className="card-h" style={{ margin: 0 }}>Recent Reports</h2>
            <Link to="/reports" className="text-link-strong" style={{ fontSize: "0.82rem" }}>
              View all →
            </Link>
          </div>
          {reports.length === 0 ? (
            <div className="empty-state-box">No diagnostic reports saved yet.</div>
          ) : (
            <div className="table-scroll">
              <table className="saas-table">
                <thead>
                  <tr>
                    <th>Patient</th>
                    <th>Prediction</th>
                    <th>Conf.</th>
                    <th>Modalities</th>
                    <th>Open</th>
                  </tr>
                </thead>
                <tbody>
                  {reports.slice(0, 5).map((r) => (
                    <tr key={r.id}>
                      <td><strong>{r.patient_identifier ?? r.case_id.slice(0, 8)}</strong></td>
                      <td>{r.prediction}</td>
                      <td className="tabular-nums">{formatPercent(r.confidence)}</td>
                      <td>{r.modalities_used.map(formatModalityLabel).join(", ")}</td>
                      <td>
                        <Link to={`/results/${encodeURIComponent(r.id)}`} className="btn btn-xs">
                          Result
                        </Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>

      {/* Operator Session Footer */}
      {user && (
        <div className="saas-card" style={{ marginTop: "1.25rem", display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem" }}>
          <div style={{ fontSize: "0.85rem", color: "#334155" }}>
            Operator: <strong>{user.name}</strong> ({user.email}) &bull; Role: <strong style={{ textTransform: "capitalize" }}>{user.role}</strong>
          </div>
          <button type="button" className="btn btn-xs" onClick={() => void logout()}>
            Sign Out
          </button>
        </div>
      )}
    </div>
  );
}
