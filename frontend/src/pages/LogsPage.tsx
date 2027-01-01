import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { PageSkeleton, RetryableError } from "../components/ErrorBoundary";
import { SaasCard, StatusBadge } from "../components/ui";
import { fetchAuditLogs } from "../services/api";
import type { AuditLogsResponse } from "../types";

export function LogsPage() {
  const [data, setData] = useState<AuditLogsResponse | null>(null);
  const [level, setLevel] = useState<string>("");
  const [search, setSearch] = useState<string>("");
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      setData(await fetchAuditLogs({ level: level || undefined, search: search || undefined, limit: 150 }));
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load audit logs (Admin role required).");
    } finally {
      setLoading(false);
    }
  }, [level, search]);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <div className="saas-section" style={{ display: "flex", flexDirection: "column", gap: "1.2rem" }}>
      <header style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-end", flexWrap: "wrap", gap: "1rem" }}>
        <div>
          <span className="tech-pill" style={{ marginBottom: "0.45rem" }}>
            Module 2 — Structured Request &amp; Inference Observability (Admin Only)
          </span>
          <h1 style={{ margin: 0, fontSize: "1.8rem", fontWeight: 800, letterSpacing: "-0.025em", color: "#0f172a" }}>
            Structured Audit &amp; System Logs
          </h1>
          <p className="card-sub" style={{ marginTop: "0.3rem", marginBottom: 0 }}>
            Inspect Trace Request IDs, authenticated operator IDs, HTTP latencies, PyTorch model timings, warnings, and errors.
          </p>
        </div>

        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
          <button type="button" className="btn btn-navy btn-xs" disabled={loading} onClick={() => void load()}>
            {loading ? "Refreshing..." : "Refresh Logs"}
          </button>
          <Link to="/admin" className="btn btn-xs">&larr; Admin Dashboard</Link>
        </div>
      </header>

      <SaasCard>
        <div style={{ display: "flex", gap: "0.75rem", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between" }}>
          <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", alignItems: "center" }}>
            <input
              type="search"
              className="input-field"
              style={{ width: 260 }}
              placeholder="Filter endpoint, request_id, user_id..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
            <select
              className="input-field"
              style={{ width: 150 }}
              value={level}
              onChange={(e) => setLevel(e.target.value)}
              aria-label="Filter log level"
            >
              <option value="">All Levels</option>
              <option value="INFO">INFO</option>
              <option value="WARNING">WARNING</option>
              <option value="ERROR">ERROR</option>
            </select>
          </div>

          {data && (
            <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
              <StatusBadge tone="neutral">Total: {data.total_logs}</StatusBadge>
              <StatusBadge tone="warning">Warnings: {data.warning_count}</StatusBadge>
              <StatusBadge tone="danger">Errors: {data.error_count}</StatusBadge>
            </div>
          )}
        </div>
      </SaasCard>

      {loading && !data && <PageSkeleton cards={3} />}
      {errorMsg && <RetryableError message={errorMsg} onRetry={() => void load()} />}

      {data && (
        <SaasCard>
          <div className="table-scroll">
            <table className="saas-table tabular-nums">
              <thead>
                <tr>
                  <th>Timestamp</th>
                  <th>Level</th>
                  <th>Type</th>
                  <th>Request ID</th>
                  <th>User ID</th>
                  <th>API Endpoint</th>
                  <th>Status</th>
                  <th>Latency</th>
                  <th>Model Time</th>
                </tr>
              </thead>
              <tbody>
                {data.logs.length === 0 ? (
                  <tr><td colSpan={9}>No matching audit log events recorded.</td></tr>
                ) : (
                  data.logs.map((row) => (
                    <tr key={row.id}>
                      <td>{new Date(row.created_at).toLocaleTimeString()}</td>
                      <td>
                        <StatusBadge tone={row.level === "ERROR" ? "danger" : row.level === "WARNING" ? "warning" : "info"}>
                          {row.level}
                        </StatusBadge>
                      </td>
                      <td>{row.event_type}</td>
                      <td><code>{row.request_id ?? "—"}</code></td>
                      <td><code>{row.user_id ? row.user_id.slice(0, 8) : "anon"}</code></td>
                      <td><code>{row.method} {row.endpoint}</code></td>
                      <td>{row.status_code}</td>
                      <td>{row.latency_ms.toFixed(1)} ms</td>
                      <td>{row.model_time_ms != null ? `${row.model_time_ms.toFixed(1)} ms` : "—"}</td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </SaasCard>
      )}
    </div>
  );
}
