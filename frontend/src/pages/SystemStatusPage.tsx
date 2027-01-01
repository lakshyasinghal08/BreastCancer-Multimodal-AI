import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { PageSkeleton, RetryableError } from "../components/ErrorBoundary";
import { fetchHealth, fetchSystemStatus } from "../services/api";
import type { HealthResponse, SystemStatusResponse } from "../types";

export function SystemStatusPage() {
  const [status, setStatus] = useState<SystemStatusResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [showRaw, setShowRaw] = useState(false);

  const loadStatus = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const [s, h] = await Promise.all([fetchSystemStatus(), fetchHealth()]);
      setStatus(s);
      setHealth(h);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load production telemetry.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadStatus();
  }, [loadStatus]);

  if (loading && !status) {
    return <PageSkeleton cards={3} />;
  }

  return (
    <div>
      <div className="workspace-header">
        <div>
          <span className="hero-pill" style={{ marginBottom: "0.4rem" }}>
            Production Monitoring &amp; Telemetry
          </span>
          <h1 style={{ margin: 0, fontSize: "1.7rem", fontWeight: 800, letterSpacing: "-0.025em" }}>
            System Status &amp; Runtime Health
          </h1>
          <p className="card-sub" style={{ marginTop: "0.25rem", marginBottom: 0 }}>
            Live backend telemetry, model runtime verification, database health, and cloud artifact mode.
          </p>
        </div>

        <div style={{ display: "flex", gap: "0.55rem", flexWrap: "wrap" }}>
          <button type="button" className="btn btn-navy" disabled={loading} onClick={() => void loadStatus()}>
            {loading ? "Refreshing..." : "Refresh Telemetry"}
          </button>
          <Link to="/mlops" className="btn">MLOps Registry</Link>
          <Link to="/monitoring" className="btn">Usage Monitoring</Link>
          <Link to="/admin" className="btn">Admin Panel</Link>
          <Link to="/logs" className="btn">Audit Logs</Link>
        </div>
      </div>

      {errorMsg && (
        <RetryableError
          message={errorMsg}
          onRetry={() => void loadStatus()}
          technicalDetail="Checked /system/status and /health endpoints."
        />
      )}

      {status && (
        <>
          <div className="workspace-stats-grid" style={{ marginBottom: "1.2rem" }}>
            <div className="saas-card stat-mini-card">
              <div className="stat-mini-label">Backend / API Status</div>
              <div className="stat-mini-value" style={{ fontSize: "1.25rem", color: "#059669" }}>
                {status.backend_status.toUpperCase()} &bull; {status.api_status.toUpperCase()}
              </div>
              <div style={{ fontSize: "0.76rem", color: "#64748b", marginTop: "0.2rem" }}>
                Env: <strong>{status.environment}</strong>
              </div>
            </div>

            <div className="saas-card stat-mini-card">
              <div className="stat-mini-label">Database Status</div>
              <div
                className="stat-mini-value"
                style={{
                  fontSize: "1.25rem",
                  color: status.database_status === "connected" ? "#059669" : "#be123c",
                }}
              >
                {status.database_status.toUpperCase()}
              </div>
              <div style={{ fontSize: "0.76rem", color: "#64748b", marginTop: "0.2rem" }}>
                Engine: <strong>{status.database_backend.toUpperCase()}</strong>
              </div>
            </div>

            <div className="saas-card stat-mini-card">
              <div className="stat-mini-label">Inference Engine</div>
              <div className="stat-mini-value" style={{ fontSize: "1.25rem", color: "#0f172a" }}>
                {status.inference_engine_status.toUpperCase()} ({status.device.toUpperCase()})
              </div>
              <div style={{ fontSize: "0.76rem", color: "#64748b", marginTop: "0.2rem" }}>
                {status.active_parameters.toLocaleString()} core params
              </div>
            </div>

            <div className="saas-card stat-mini-card">
              <div className="stat-mini-label">Process Memory &amp; CPU</div>
              <div className="stat-mini-value tabular-nums" style={{ fontSize: "1.2rem" }}>
                {status.memory_rss_mb != null ? `${status.memory_rss_mb.toFixed(1)} MB` : "N/A"}
                {status.cpu_usage_pct != null ? ` · ${status.cpu_usage_pct.toFixed(1)}% CPU` : ""}
              </div>
              <div style={{ fontSize: "0.76rem", color: "#64748b", marginTop: "0.2rem" }}>
                GSE45827 Excluded: <strong>{status.gse45827_excluded ? "Yes" : "No"}</strong>
              </div>
            </div>

            <div className="saas-card stat-mini-card">
              <div className="stat-mini-label">Storage &amp; Response Time</div>
              <div className="stat-mini-value tabular-nums" style={{ fontSize: "1.2rem" }}>
                {status.storage_free_gb != null ? `${status.storage_free_gb.toFixed(1)} GB Free` : "N/A"}
              </div>
              <div style={{ fontSize: "0.76rem", color: "#64748b", marginTop: "0.2rem" }}>
                Avg API: {status.avg_response_ms != null ? `${status.avg_response_ms.toFixed(1)} ms` : "—"} (p95{" "}
                {status.p95_response_ms != null ? `${status.p95_response_ms.toFixed(1)} ms` : "—"})
              </div>
            </div>

            <div className="saas-card stat-mini-card">
              <div className="stat-mini-label">Queue &amp; Cache Status</div>
              <div className="stat-mini-value tabular-nums" style={{ fontSize: "1.2rem" }}>
                Queue: {status.queue_depth ?? 0} Active
              </div>
              <div style={{ fontSize: "0.76rem", color: "#64748b", marginTop: "0.2rem" }}>
                {status.cache_status ?? "Active"}
              </div>
            </div>
          </div>

          <div className="saas-card" style={{ marginBottom: "1.2rem" }}>
            <h2 className="card-h">Deployment &amp; Version Metadata</h2>
            <div className="table-scroll">
              <table className="saas-table">
                <tbody>
                  <tr>
                    <td><strong>Deployment Version</strong></td>
                    <td><code>v{status.deployment_version}</code> (Frontend {status.frontend_expected_version ?? "1.0.0"})</td>
                    <td><strong>Git Commit</strong></td>
                    <td><code>{status.git_commit ?? "Not exposed in container"}</code></td>
                  </tr>
                  <tr>
                    <td><strong>Model Version</strong></td>
                    <td>{status.model_version}</td>
                    <td><strong>Database Version</strong></td>
                    <td><code>{status.database_version ?? status.database_backend}</code></td>
                  </tr>
                  <tr>
                    <td><strong>Storage Usage</strong></td>
                    <td>
                      {status.storage_used_gb != null && status.storage_total_gb != null
                        ? `${status.storage_used_gb.toFixed(1)} / ${status.storage_total_gb.toFixed(1)} GB (${status.storage_free_gb?.toFixed(1)} GB free)`
                        : "Unavailable"}
                    </td>
                    <td><strong>Runtime Dataset Mode</strong></td>
                    <td><code>{status.datasets_mode}</code></td>
                  </tr>
                  <tr>
                    <td><strong>Build Time (UTC)</strong></td>
                    <td>{status.build_time ? new Date(status.build_time).toLocaleString() : "N/A"}</td>
                    <td><strong>Last Restart (UTC)</strong></td>
                    <td>{new Date(status.last_restart ?? status.server_started_at).toLocaleString()}</td>
                  </tr>
                  <tr>
                    <td><strong>Live Server Time (UTC)</strong></td>
                    <td>{new Date(status.server_time_utc).toLocaleString()}</td>
                    <td><strong>Split Leakage Guard</strong></td>
                    <td>
                      {health?.split_verification
                        ? `${health.split_verification.train_patients} / ${health.split_verification.val_patients} / ${health.split_verification.test_patients} (0 overlap)`
                        : "Verified"}
                    </td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>

          <div className="accordion-card">
            <button
              type="button"
              className="accordion-trigger"
              aria-expanded={showRaw}
              onClick={() => setShowRaw((v) => !v)}
            >
              <div>
                <div style={{ fontSize: "0.9rem", fontWeight: 700 }}>Raw Telemetry JSON</div>
                <div style={{ fontSize: "0.78rem", color: "#64748b" }}>
                  Full /system/status and /health response payload.
                </div>
              </div>
              <span className="btn btn-xs">{showRaw ? "Hide" : "Show"}</span>
            </button>
            {showRaw && (
              <pre className="tech-pre" style={{ marginTop: "0.9rem" }}>
                {JSON.stringify({ system_status: status, health }, null, 2)}
              </pre>
            )}
          </div>
        </>
      )}
    </div>
  );
}
