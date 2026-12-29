import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { PageSkeleton, RetryableError } from "../components/ErrorBoundary";
import { useToast } from "../hooks/useToast";
import { downloadReportPdf, listReports } from "../services/api";
import type { DiagnosticReportSummary } from "../types";
import { formatPercent } from "../utils/formatters";
import { formatModalityLabel } from "../utils/validators";

export function ReportsPage() {
  const { showToast } = useToast();
  const [reports, setReports] = useState<DiagnosticReportSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [page, setPage] = useState(1);
  const pageSize = 10;

  const [search, setSearch] = useState("");
  const [taskFilter, setTaskFilter] = useState("");
  const [triageFilter, setTriageFilter] = useState("");

  const loadReports = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const rows = await listReports({
        search,
        task_type: taskFilter,
        triage_tier: triageFilter,
      });
      setReports(rows);
      setPage(1);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load diagnostic report history.");
    } finally {
      setLoading(false);
    }
  }, [search, taskFilter, triageFilter]);

  const totalPages = Math.max(1, Math.ceil(reports.length / pageSize));
  const pagedReports = reports.slice((page - 1) * pageSize, page * pageSize);

  const handlePdf = async (reportId: string) => {
    try {
      await downloadReportPdf(reportId);
      showToast("PDF report downloaded.", "success");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "PDF export failed.", "error");
    }
  };

  useEffect(() => {
    void loadReports();
  }, [loadReports]);

  return (
    <div>
      <div className="workspace-header">
        <div>
          <h1 style={{ margin: 0, fontSize: "1.7rem", fontWeight: 800, letterSpacing: "-0.025em" }}>
            Diagnostic Reports &amp; History
          </h1>
          <p className="card-sub" style={{ marginTop: "0.25rem", marginBottom: 0 }}>
            Searchable audit trail of real persisted PyTorch multimodal evaluations. Inspect any saved clinical report again without storing raw images.
          </p>
        </div>
        <Link to="/analyze" className="btn-primary-nav">
          + New AI Analysis
        </Link>
      </div>

      {errorMsg && <RetryableError message={errorMsg} onRetry={() => void loadReports()} />}

      <div className="saas-card" style={{ marginBottom: "1.25rem", padding: "0.95rem 1.15rem" }}>
        <div className="filter-bar">
          <input
            type="search"
            className="input-field"
            style={{ flex: "1 1 240px", maxWidth: "340px" }}
            placeholder="Search by patient ID, prediction, or model..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            aria-label="Search diagnostic reports"
          />
          <select
            className="select-field"
            style={{ width: "auto", minWidth: "160px", marginBottom: 0 }}
            value={taskFilter}
            onChange={(e) => setTaskFilter(e.target.value)}
            aria-label="Filter reports by task"
          >
            <option value="">All Tasks</option>
            <option value="diagnosis">Diagnosis</option>
            <option value="t_stage">T-Stage</option>
            <option value="survival">Survival</option>
          </select>
          <select
            className="select-field"
            style={{ width: "auto", minWidth: "190px", marginBottom: 0 }}
            value={triageFilter}
            onChange={(e) => setTriageFilter(e.target.value)}
            aria-label="Filter reports by triage tier"
          >
            <option value="">All Triage Tiers</option>
            <option value="Tier 1">Tier 1 — AutoReport</option>
            <option value="Tier 2">Tier 2 — StandardReview</option>
            <option value="Tier 3">Tier 3 — EscalateUncertain</option>
          </select>
        </div>
      </div>

      {loading && reports.length === 0 ? (
        <PageSkeleton cards={2} />
      ) : (
        <div className="saas-card">
          <h2 className="card-h">Saved Reports ({reports.length})</h2>
          {reports.length === 0 ? (
            <div className="empty-state-box">
              <p style={{ margin: "0 0 0.75rem 0" }}>
                No diagnostic reports stored matching your filters. Run an analysis in <strong>AI Analysis</strong> to generate your first persisted clinical report, or explore the public Sample Dataset Library.
              </p>
              <div style={{ display: "flex", gap: "0.5rem", justifyContent: "center", flexWrap: "wrap" }}>
                <Link to="/analyze?mode=upload" className="btn btn-navy btn-xs">
                  + Run Clinical Analysis
                </Link>
                <Link to="/analyze?mode=sample" className="btn btn-xs">
                  Open Sample Dataset Library
                </Link>
              </div>
            </div>
          ) : (
            <div className="table-scroll">
              <table className="saas-table">
                <thead>
                  <tr>
                    <th>Patient ID</th>
                    <th>Task</th>
                    <th>Prediction</th>
                    <th>Confidence</th>
                    <th>Uncertainty (σ)</th>
                    <th>Triage Tier</th>
                    <th>Used Modalities</th>
                    <th>Missing Modalities</th>
                    <th>Latency</th>
                    <th>Timestamp</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {pagedReports.map((rep) => (
                    <tr key={rep.id}>
                      <td><strong>{rep.patient_identifier ?? rep.case_id.slice(0, 8)}</strong></td>
                      <td>{rep.task_type ?? "—"}</td>
                      <td><strong>{rep.prediction}</strong></td>
                      <td className="tabular-nums">{formatPercent(rep.confidence)}</td>
                      <td className="tabular-nums">{rep.uncertainty.toFixed(4)}</td>
                      <td>{rep.triage_tier}</td>
                      <td>{rep.modalities_used.map(formatModalityLabel).join(", ")}</td>
                      <td>{rep.missing_modalities.map(formatModalityLabel).join(", ") || "None"}</td>
                      <td className="tabular-nums">{rep.latency_ms.toFixed(1)} ms</td>
                      <td>{new Date(rep.created_at).toLocaleString()}</td>
                      <td>
                        <div style={{ display: "flex", gap: "0.35rem" }}>
                          <Link
                            to={`/results/${encodeURIComponent(rep.id)}`}
                            className="btn-primary-nav"
                            style={{ padding: "0.3rem 0.65rem", fontSize: "0.75rem" }}
                          >
                            Result
                          </Link>
                          <Link
                            to={`/explainability/${encodeURIComponent(rep.id)}`}
                            className="btn btn-xs"
                          >
                            XAI
                          </Link>
                          <button
                            type="button"
                            className="btn btn-xs"
                            onClick={() => void handlePdf(rep.id)}
                          >
                            PDF
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {reports.length > pageSize && (
            <div className="pagination-bar">
              <button type="button" className="btn btn-xs" disabled={page <= 1} onClick={() => setPage((p) => p - 1)}>
                Previous
              </button>
              <span className="tabular-nums" style={{ fontSize: "0.8rem", color: "#64748b" }}>
                Page {page} of {totalPages}
              </span>
              <button type="button" className="btn btn-xs" disabled={page >= totalPages} onClick={() => setPage((p) => p + 1)}>
                Next
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
