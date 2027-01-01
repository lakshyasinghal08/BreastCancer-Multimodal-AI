import { useCallback, useEffect, useState } from "react";
import { PageSkeleton, RetryableError } from "../../components/ErrorBoundary";
import { SaasCard, StatusBadge } from "../../components/ui";
import { fetchEnterpriseAuditLogs } from "../../services/api";
import type { EnterpriseAuditLogItem } from "../../types";

export function EnterpriseAuditDashboardPage() {
  const [logs, setLogs] = useState<EnterpriseAuditLogItem[]>([]);
  const [actionFilter, setActionFilter] = useState("");
  const [search, setSearch] = useState("");
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      setLogs(
        await fetchEnterpriseAuditLogs({
          action: actionFilter || undefined,
          search: search.trim() || undefined,
          limit: 150,
        })
      );
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load enterprise audit logs.");
    } finally {
      setLoading(false);
    }
  }, [actionFilter, search]);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <div className="saas-section" style={{ display: "flex", flexDirection: "column", gap: "1.2rem" }}>
      <header style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-end", flexWrap: "wrap", gap: "1rem" }}>
        <div>
          <span className="tech-pill" style={{ marginBottom: "0.45rem" }}>Hospital Compliance Ledger</span>
          <h1 style={{ margin: 0, fontSize: "1.75rem", fontWeight: 800, color: "#0f172a" }}>Enterprise Audit Trail</h1>
          <p className="card-sub" style={{ marginTop: "0.25rem", marginBottom: 0 }}>
            Immutable organization-isolated record of logins, patient/case events, predictions, report downloads, and RBAC changes.
          </p>
        </div>
        <button type="button" className="btn btn-xs" onClick={() => void load()}>Refresh Audit Trail</button>
      </header>

      <SaasCard>
        <div className="filter-bar">
          <input
            type="search"
            className="input-field"
            style={{ maxWidth: "320px" }}
            placeholder="Filter by user email, action, or resource ID..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
          <select
            className="select-field"
            style={{ width: "auto", minWidth: "200px", marginBottom: 0 }}
            value={actionFilter}
            onChange={(e) => setActionFilter(e.target.value)}
            aria-label="Filter by audit action"
          >
            <option value="">All Audit Actions</option>
            <option value="LOGIN">LOGIN</option>
            <option value="LOGOUT">LOGOUT</option>
            <option value="PATIENT_CREATED">PATIENT_CREATED</option>
            <option value="CASE_CREATED">CASE_CREATED</option>
            <option value="CASE_ASSIGNED">CASE_ASSIGNED</option>
            <option value="PREDICTION_GENERATED">PREDICTION_GENERATED</option>
            <option value="CASE_REVIEW">CASE_REVIEW</option>
            <option value="CASE_APPROVED">CASE_APPROVED</option>
            <option value="CLINICAL_NOTE_ADDED">CLINICAL_NOTE_ADDED</option>
            <option value="REPORT_DOWNLOADED">REPORT_DOWNLOADED</option>
            <option value="USER_INVITED">USER_INVITED</option>
            <option value="PERMISSION_CHANGED">PERMISSION_CHANGED</option>
          </select>
        </div>
      </SaasCard>

      {loading && logs.length === 0 && <PageSkeleton cards={2} />}
      {errorMsg && <RetryableError message={errorMsg} onRetry={() => void load()} />}

      <SaasCard>
        <div className="table-scroll">
          <table className="saas-table tabular-nums">
            <thead>
              <tr>
                <th>Timestamp</th>
                <th>User &amp; Role</th>
                <th>Action</th>
                <th>Resource</th>
                <th>IP Address</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {logs.length === 0 ? (
                <tr><td colSpan={6}>No matching enterprise audit entries recorded yet.</td></tr>
              ) : (
                logs.map((row) => (
                  <tr key={row.id}>
                    <td style={{ whiteSpace: "nowrap", fontSize: "0.78rem" }}>{new Date(row.created_at).toLocaleString()}</td>
                    <td>
                      <div style={{ fontWeight: 600, fontSize: "0.82rem" }}>{row.user_email || "System"}</div>
                      <div style={{ fontSize: "0.72rem", color: "#64748b" }}>{row.user_role || "—"}</div>
                    </td>
                    <td><code>{row.action}</code></td>
                    <td style={{ fontSize: "0.78rem" }}>
                      {row.resource_type} {row.resource_id ? `(${row.resource_id.slice(0, 10)})` : ""}
                    </td>
                    <td style={{ fontSize: "0.78rem" }}>{row.ip_address}</td>
                    <td>
                      <StatusBadge tone={row.status === "success" ? "success" : "danger"}>{row.status}</StatusBadge>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </SaasCard>
    </div>
  );
}
