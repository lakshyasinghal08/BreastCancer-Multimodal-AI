import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { PageSkeleton, RetryableError } from "../components/ErrorBoundary";
import { SaasCard, StatusBadge } from "../components/ui";
import { useToast } from "../hooks/useToast";
import { downloadAdminCsvExport, fetchAdminOverview } from "../services/api";
import type { AdminOverviewResponse } from "../types";

export function AdminDashboardPage() {
  const [data, setData] = useState<AdminOverviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [exporting, setExporting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const { showToast } = useToast();

  const load = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      setData(await fetchAdminOverview());
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load Admin Dashboard (Admin role required).");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const handleExport = async () => {
    setExporting(true);
    try {
      await downloadAdminCsvExport();
      showToast("Exported MammoSense admin statistics CSV.", "success");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Failed to export CSV.", "error");
    } finally {
      setExporting(false);
    }
  };

  return (
    <div className="saas-section" style={{ display: "flex", flexDirection: "column", gap: "1.2rem" }}>
      <header style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-end", flexWrap: "wrap", gap: "1rem" }}>
        <div>
          <span className="tech-pill" style={{ marginBottom: "0.45rem" }}>
            Module 4 — Restricted Administrator Control Plane
          </span>
          <h1 style={{ margin: 0, fontSize: "1.8rem", fontWeight: 800, letterSpacing: "-0.025em", color: "#0f172a" }}>
            Admin Governance Dashboard
          </h1>
          <p className="card-sub" style={{ marginTop: "0.3rem", marginBottom: 0 }}>
            Manage workspace operators, inspect platform health/deployment status, audit case/report activity, and export statistics.
          </p>
        </div>

        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
          <button type="button" className="btn btn-navy btn-xs" disabled={exporting} onClick={() => void handleExport()}>
            {exporting ? "Exporting CSV..." : "Export Statistics CSV"}
          </button>
          <Link to="/organization" className="btn btn-xs">Organizations &rarr;</Link>
          <Link to="/departments" className="btn btn-xs">Departments</Link>
          <Link to="/users" className="btn btn-xs">Users</Link>
          <Link to="/roles" className="btn btn-xs">Permissions</Link>
          <Link to="/audit" className="btn btn-xs">Enterprise Audit</Link>
          <Link to="/logs" className="btn btn-xs">System Logs</Link>
          <Link to="/monitoring" className="btn btn-xs">Monitoring</Link>
          <Link to="/mlops" className="btn btn-xs">MLOps</Link>
        </div>
      </header>

      {loading && !data && <PageSkeleton cards={4} />}
      {errorMsg && <RetryableError message={errorMsg} onRetry={() => void load()} />}

      {data && (
        <>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(175px, 1fr))", gap: "0.75rem" }}>
            <div className="saas-card stat-mini-card">
              <div className="stat-mini-label">Operators / Roles</div>
              <div className="stat-mini-value tabular-nums">{data.total_users}</div>
              <div style={{ fontSize: "0.73rem", color: "#64748b" }}>
                {Object.entries(data.role_breakdown).map(([r, c]) => `${r}: ${c}`).join(" · ") || "None"}
              </div>
            </div>
            <div className="saas-card stat-mini-card">
              <div className="stat-mini-label">Patients / Cases / Reports</div>
              <div className="stat-mini-value tabular-nums">{data.total_patients} / {data.total_cases} / {data.total_reports}</div>
              <div style={{ fontSize: "0.73rem", color: "#64748b" }}>{data.total_audit_logs} audit events logged</div>
            </div>
            <div className="saas-card stat-mini-card">
              <div className="stat-mini-label">Model &amp; API Status</div>
              <div className="stat-mini-value" style={{ fontSize: "1.15rem", color: "#059669" }}>
                {data.model_status.toUpperCase()} &bull; {data.api_status.toUpperCase()}
              </div>
              <div style={{ fontSize: "0.73rem", color: "#64748b" }}>DB: {data.database_status}</div>
            </div>
            <div className="saas-card stat-mini-card">
              <div className="stat-mini-label">Deployment Env</div>
              <div className="stat-mini-value" style={{ fontSize: "1.15rem" }}>
                v{data.deployment_version}
              </div>
              <div style={{ fontSize: "0.73rem", color: "#64748b" }}>Env: {data.environment}</div>
            </div>
          </div>

          <SaasCard>
            <h2 className="card-h" style={{ marginBottom: "0.7rem" }}>Registered Operators &amp; Role Assignments</h2>
            <div className="table-scroll">
              <table className="saas-table tabular-nums">
                <thead>
                  <tr>
                    <th>Name</th>
                    <th>Email</th>
                    <th>Role</th>
                    <th>Cases</th>
                    <th>Reports</th>
                    <th>Joined</th>
                  </tr>
                </thead>
                <tbody>
                  {data.users.length === 0 ? (
                    <tr><td colSpan={6}>No registered operators.</td></tr>
                  ) : (
                    data.users.map((u) => (
                      <tr key={u.id}>
                        <td><strong>{u.name}</strong></td>
                        <td>{u.email}</td>
                        <td>
                          <StatusBadge tone={u.role === "admin" ? "warning" : u.role === "researcher" ? "info" : "success"}>
                            {u.role}
                          </StatusBadge>
                        </td>
                        <td>{u.case_count}</td>
                        <td>{u.report_count}</td>
                        <td>{new Date(u.created_at).toLocaleDateString()}</td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </SaasCard>

          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(310px, 1fr))", gap: "1rem" }}>
            <SaasCard>
              <h3 style={{ margin: "0 0 0.65rem", fontSize: "0.96rem" }}>Recent Diagnostic Reports</h3>
              <div className="table-scroll">
                <table className="saas-table tabular-nums">
                  <thead>
                    <tr>
                      <th>Report</th>
                      <th>Prediction</th>
                      <th>Conf.</th>
                      <th>Latency</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.recent_reports.length === 0 ? (
                      <tr><td colSpan={4}>No reports stored.</td></tr>
                    ) : (
                      data.recent_reports.map((r) => (
                        <tr key={String(r.id)}>
                          <td><code>{String(r.id).slice(0, 8)}</code></td>
                          <td>{String(r.prediction)}</td>
                          <td>{(Number(r.confidence) * 100).toFixed(1)}%</td>
                          <td>{Number(r.latency_ms).toFixed(0)} ms</td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </SaasCard>

            <SaasCard>
              <h3 style={{ margin: "0 0 0.65rem", fontSize: "0.96rem" }}>Recent Clinical Cases</h3>
              <div className="table-scroll">
                <table className="saas-table tabular-nums">
                  <thead>
                    <tr>
                      <th>Case</th>
                      <th>Task</th>
                      <th>Status</th>
                      <th>Created</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.recent_cases.length === 0 ? (
                      <tr><td colSpan={4}>No cases stored.</td></tr>
                    ) : (
                      data.recent_cases.map((c) => (
                        <tr key={String(c.id)}>
                          <td><code>{String(c.id).slice(0, 8)}</code></td>
                          <td>{String(c.task_type)}</td>
                          <td><StatusBadge tone="info">{String(c.status)}</StatusBadge></td>
                          <td>{new Date(String(c.created_at)).toLocaleDateString()}</td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>
            </SaasCard>
          </div>
        </>
      )}
    </div>
  );
}
