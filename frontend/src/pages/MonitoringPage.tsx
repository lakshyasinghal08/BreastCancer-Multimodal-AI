import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { PageSkeleton, RetryableError } from "../components/ErrorBoundary";
import { SaasCard, StatusBadge } from "../components/ui";
import { fetchMonitoringMetrics } from "../services/api";
import type { MonitoringMetricsResponse } from "../types";

export function MonitoringPage() {
  const [metrics, setMetrics] = useState<MonitoringMetricsResponse | null>(null);
  const [horizon, setHorizon] = useState<"daily" | "weekly" | "monthly">("daily");
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      setMetrics(await fetchMonitoringMetrics());
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load monitoring telemetry.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const usageBuckets =
    metrics == null
      ? []
      : horizon === "daily"
        ? metrics.daily_usage
        : horizon === "weekly"
          ? metrics.weekly_usage
          : metrics.monthly_usage;

  const maxReq = Math.max(...usageBuckets.map((b) => b.requests), 1);

  return (
    <div className="saas-section" style={{ display: "flex", flexDirection: "column", gap: "1.2rem" }}>
      <header style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-end", flexWrap: "wrap", gap: "1rem" }}>
        <div>
          <span className="tech-pill" style={{ marginBottom: "0.45rem" }}>
            Module 3 — Real-Time Usage &amp; Performance Monitoring
          </span>
          <h1 style={{ margin: 0, fontSize: "1.8rem", fontWeight: 800, letterSpacing: "-0.025em", color: "#0f172a" }}>
            Metrics &amp; Usage Monitoring
          </h1>
          <p className="card-sub" style={{ marginTop: "0.3rem", marginBottom: 0 }}>
            Live operational analytics computed directly from persisted request telemetry, diagnostic reports, and clinical cases.
          </p>
        </div>

        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
          <button type="button" className="btn btn-navy btn-xs" disabled={loading} onClick={() => void load()}>
            {loading ? "Refreshing..." : "Refresh Metrics"}
          </button>
          <Link to="/system-status" className="btn btn-xs">System Status</Link>
          <Link to="/mlops" className="btn btn-xs">MLOps Registry</Link>
        </div>
      </header>

      {loading && !metrics && <PageSkeleton cards={4} />}
      {errorMsg && <RetryableError message={errorMsg} onRetry={() => void load()} />}

      {metrics && (
        <>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(185px, 1fr))", gap: "0.75rem" }}>
            <div className="saas-card stat-mini-card">
              <div className="stat-mini-label">Total API Requests</div>
              <div className="stat-mini-value tabular-nums">{metrics.total_requests.toLocaleString()}</div>
              <div style={{ fontSize: "0.74rem", color: "#64748b" }}>In-flight queue: {metrics.queue_depth}</div>
            </div>
            <div className="saas-card stat-mini-card">
              <div className="stat-mini-label">Prediction Count</div>
              <div className="stat-mini-value tabular-nums" style={{ color: "#0f4c81" }}>{metrics.total_predictions.toLocaleString()}</div>
              <div style={{ fontSize: "0.74rem", color: "#64748b" }}>{metrics.persisted_reports_count} saved DB reports</div>
            </div>
            <div className="saas-card stat-mini-card">
              <div className="stat-mini-label">Average / p95 Latency</div>
              <div className="stat-mini-value tabular-nums">{metrics.average_latency_ms.toFixed(1)} ms</div>
              <div style={{ fontSize: "0.74rem", color: "#64748b" }}>p95: {metrics.p95_latency_ms.toFixed(1)} ms</div>
            </div>
            <div className="saas-card stat-mini-card">
              <div className="stat-mini-label">Average Model Confidence</div>
              <div className="stat-mini-value tabular-nums">
                {metrics.average_confidence != null ? `${(metrics.average_confidence * 100).toFixed(1)}%` : "No reports yet"}
              </div>
              <div style={{ fontSize: "0.74rem", color: "#64748b" }}>
                Model time: {metrics.average_model_time_ms != null ? `${metrics.average_model_time_ms.toFixed(1)} ms` : "N/A"}
              </div>
            </div>
            <div className="saas-card stat-mini-card">
              <div className="stat-mini-label">Success / Failure Rate</div>
              <div className="stat-mini-value tabular-nums" style={{ color: "#059669" }}>
                {metrics.success_rate_pct.toFixed(1)}%
              </div>
              <div style={{ fontSize: "0.74rem", color: metrics.failure_rate_pct > 5 ? "#dc2626" : "#64748b" }}>
                Failure rate: {metrics.failure_rate_pct.toFixed(2)}%
              </div>
            </div>
          </div>

          <SaasCard>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.65rem", marginBottom: "0.85rem" }}>
              <div>
                <h2 className="card-h" style={{ margin: 0 }}>Daily, Weekly &amp; Monthly Request Telemetry</h2>
                <p className="card-sub" style={{ margin: "0.2rem 0 0" }}>
                  Traffic volume, live inference calls, and HTTP error counts across observed time windows.
                </p>
              </div>
              <div style={{ display: "flex", gap: "0.4rem" }}>
                {(["daily", "weekly", "monthly"] as const).map((h) => (
                  <button
                    key={h}
                    type="button"
                    className={`btn btn-xs ${horizon === h ? "btn-navy" : ""}`}
                    onClick={() => setHorizon(h)}
                  >
                    {h.charAt(0).toUpperCase() + h.slice(1)}
                  </button>
                ))}
              </div>
            </div>

            {usageBuckets.length === 0 ? (
              <div style={{ fontSize: "0.84rem", color: "#64748b" }}>No recorded API requests in this window yet.</div>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: "0.55rem" }}>
                {usageBuckets.map((b) => (
                  <div key={b.label} style={{ display: "grid", gridTemplateColumns: "110px 1fr 180px", gap: "0.75rem", alignItems: "center", fontSize: "0.8rem" }}>
                    <span className="tabular-nums" style={{ fontWeight: 700, color: "#0f172a" }}>{b.label}</span>
                    <div style={{ height: 10, background: "#f1f5f9", borderRadius: 99, overflow: "hidden" }}>
                      <div style={{ width: `${Math.max(4, (b.requests / maxReq) * 100)}%`, height: "100%", background: "#0f4c81", borderRadius: 99 }} />
                    </div>
                    <span className="tabular-nums" style={{ textAlign: "right", color: "#475569" }}>
                      {b.requests} reqs &bull; {b.predictions} pred &bull; {b.errors} err
                    </span>
                  </div>
                ))}
              </div>
            )}
          </SaasCard>

          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(260px, 1fr))", gap: "1rem" }}>
            {[
              { title: "Prediction Distribution", rows: metrics.prediction_distribution, empty: "No saved predictions yet." },
              { title: "Case Distribution (Task Type)", rows: metrics.case_distribution, empty: "No clinical cases yet." },
              { title: "User Distribution (Roles)", rows: metrics.user_distribution, empty: "No registered operators yet." },
              { title: "Clinical Triage Distribution", rows: metrics.triage_distribution, empty: "No triage classifications yet." },
            ].map((panel) => (
              <SaasCard key={panel.title}>
                <h3 style={{ margin: "0 0 0.65rem", fontSize: "0.95rem", color: "#0f172a" }}>{panel.title}</h3>
                {panel.rows.length === 0 ? (
                  <p style={{ margin: 0, fontSize: "0.8rem", color: "#64748b" }}>{panel.empty}</p>
                ) : (
                  <div style={{ display: "flex", flexDirection: "column", gap: "0.55rem" }}>
                    {panel.rows.map((item) => (
                      <div key={item.label}>
                        <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.79rem", marginBottom: 2 }}>
                          <span style={{ fontWeight: 600, color: "#0f172a" }}>{item.label}</span>
                          <StatusBadge tone="info">{item.count} ({item.pct.toFixed(1)}%)</StatusBadge>
                        </div>
                        <div style={{ height: 6, background: "#f1f5f9", borderRadius: 99, overflow: "hidden" }}>
                          <div style={{ width: `${Math.max(4, item.pct)}%`, height: "100%", background: "#059669", borderRadius: 99 }} />
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </SaasCard>
            ))}
          </div>
        </>
      )}
    </div>
  );
}
