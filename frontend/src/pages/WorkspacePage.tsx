import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import {
  DataVizCard,
  EmptyState,
  ErrorState,
  LoadingSkeleton,
  MetricCard,
  SaasCard,
  SectionHeader,
  StatusBadge,
  WorkflowTimeline,
  type TimelineItem,
} from "../components/ui";
import { useAuth } from "../hooks/useAuth";
import { useResearchDemo } from "../hooks/useResearchDemo";
import {
  fetchBenchmarks,
  fetchEnterpriseWorkspace,
  fetchHealth,
  fetchWorkspaceSummary,
  markNotificationRead,
} from "../services/api";
import type {
  BenchmarksResponse,
  EnterpriseWorkspaceResponse,
  HealthResponse,
  WorkspaceSummaryResponse,
} from "../types";
import { formatPercent } from "../utils/formatters";
import { formatModalityLabel } from "../utils/validators";

export function WorkspacePage() {
  const { user, logout } = useAuth();
  const { launchingResearchDemo, launchResearchDemo } = useResearchDemo();
  const [summary, setSummary] = useState<WorkspaceSummaryResponse | null>(null);
  const [entWorkspace, setEntWorkspace] = useState<EnterpriseWorkspaceResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [bench, setBench] = useState<BenchmarksResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadDashboard = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const [ws, h, b, ent] = await Promise.all([
        fetchWorkspaceSummary(),
        fetchHealth(),
        fetchBenchmarks(),
        fetchEnterpriseWorkspace().catch(() => null),
      ]);
      setSummary(ws);
      setHealth(h);
      setBench(b);
      setEntWorkspace(ent);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load clinical dashboard.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadDashboard();
  }, [loadDashboard]);

  if (loading && !summary) {
    return <LoadingSkeleton cards={4} />;
  }

  const triageEntries = summary ? Object.entries(summary.triage_counts) : [];
  const predictionEntries = summary ? Object.entries(summary.prediction_counts) : [];
  const proposedCv = bench?.master_results_table.find((r) => r.model_id === "proposed_7mod");
  const faithMax = bench?.faithfulness_ablation.find((r) => String(r.perturbation).includes("w_max"));
  const scaledCal = bench?.calibration_uncertainty_summary.find((r) =>
    String(r.state).toLowerCase().includes("temperature")
  );
  const busiClean = bench?.busi_ultrasound_noise.find(
    (r) => r.noise_type === "gaussian" && Number(r.severity) === 0
  );

  // Merge recent patients, cases, and diagnostic reports into one chronological timeline
  const timelineEvents: Array<TimelineItem & { sortTs: number }> = [];
  if (summary) {
    for (const r of summary.recent_reports) {
      timelineEvents.push({
        id: `rep-${r.id}`,
        sortTs: Date.parse(r.created_at) || 0,
        title: `Report Generated: ${r.patient_identifier ?? r.case_id.slice(0, 8)} — ${r.prediction}`,
        subtitle: `Confidence ${formatPercent(r.confidence)} • ${r.triage_tier} • ${r.modalities_used.map(formatModalityLabel).join(", ")}`,
        timestamp: new Date(r.created_at).toLocaleString(),
        badge: r.triage_tier.split(" — ")[0],
        tone: r.triage_tier.includes("Tier 1") ? "success" : r.triage_tier.includes("Tier 3") ? "danger" : "warning",
        action: (
          <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
            <Link to={`/results/${encodeURIComponent(r.id)}`} className="btn btn-xs">
              View Result
            </Link>
            <Link to={`/explainability/${encodeURIComponent(r.id)}`} className="btn btn-xs">
              Explainability
            </Link>
          </div>
        ),
      });
    }
    for (const c of summary.recent_cases) {
      timelineEvents.push({
        id: `case-${c.id}`,
        sortTs: Date.parse(c.created_at) || 0,
        title: `Clinical Case: ${c.patient_identifier} (${c.task_type})`,
        subtitle: `Status: ${c.status} • ${c.report_count} report(s)`,
        timestamp: new Date(c.created_at).toLocaleString(),
        badge: c.status,
        tone: c.status === "reviewed" || c.status === "analyzed" ? "success" : "info",
        action: (
          <Link to={`/analyze?caseId=${encodeURIComponent(c.id)}`} className="btn btn-xs">
            Open in Analyze →
          </Link>
        ),
      });
    }
    for (const p of summary.recent_patients) {
      timelineEvents.push({
        id: `pt-${p.id}`,
        sortTs: Date.parse(p.created_at) || 0,
        title: `Registered Patient: ${p.patient_identifier}`,
        subtitle: `${p.case_count} linked clinical case(s)`,
        timestamp: new Date(p.created_at).toLocaleString(),
        badge: "Patient",
        tone: "neutral",
      });
    }
  }
  const sortedTimeline = timelineEvents
    .sort((a, b) => b.sortTs - a.sortTs)
    .slice(0, 8)
    .map(({ sortTs: _unused, ...item }) => item);

  const modelReady = health?.status === "ok";

  return (
    <div>
      <SectionHeader
        eyebrow={`${entWorkspace?.organization_name ?? user?.organization_name ?? "MammoSense Network"}${entWorkspace?.department_name ? ` • ${entWorkspace.department_name}` : ""} • Role: ${user?.role?.toUpperCase() ?? "OPERATOR"}`}
        title="Enterprise Clinical Operations Workspace"
        subtitle={
          <>
            Signed in as <strong>{user?.name}</strong>. Personalized assigned cases, pending reviews, clinical notifications, and live model telemetry.
          </>
        }
        actions={
          <>
            <Link to="/organization" className="btn">Organization</Link>
            <Link to="/patients" className="btn">Patients</Link>
            <Link to="/cases" className="btn">Cases</Link>
            <Link to="/reports" className="btn">Reports</Link>
            <Link to="/analyze" className="btn-primary-nav">+ New Analysis →</Link>
          </>
        }
      />

      {entWorkspace && (
        <SaasCard className="">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem", marginBottom: "0.7rem" }}>
            <h2 className="card-h" style={{ margin: 0 }}>Personalized Role Queue &amp; Collaboration Alerts</h2>
            <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
              <StatusBadge tone="info">Pending Reviews: {entWorkspace.pending_reviews_count}</StatusBadge>
              <StatusBadge tone={entWorkspace.high_risk_cases_count > 0 ? "danger" : "success"}>
                High Risk: {entWorkspace.high_risk_cases_count}
              </StatusBadge>
              <StatusBadge tone="warning">Unread Alerts: {entWorkspace.unread_notifications_count}</StatusBadge>
            </div>
          </div>

          {entWorkspace.notifications.length > 0 && (
            <div style={{ display: "flex", flexDirection: "column", gap: "0.45rem" }}>
              {entWorkspace.notifications.slice(0, 4).map((n) => (
                <div
                  key={n.id}
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    gap: "0.65rem",
                    padding: "0.55rem 0.75rem",
                    borderRadius: "8px",
                    background: n.is_read ? "#f8fafc" : "#eff6ff",
                    border: "1px solid #e2e8f0",
                  }}
                >
                  <div style={{ fontSize: "0.81rem" }}>
                    <strong>{n.title}:</strong> {n.message}
                  </div>
                  {!n.is_read && (
                    <button
                      type="button"
                      className="btn btn-xs"
                      onClick={async () => {
                        await markNotificationRead(n.id);
                        void loadDashboard();
                      }}
                    >
                      Mark Read
                    </button>
                  )}
                </div>
              ))}
            </div>
          )}
        </SaasCard>
      )}

      {errorMsg && <ErrorState message={errorMsg} onRetry={() => void loadDashboard()} />}

      {/* 1. System Overview */}
      <SaasCard className="" highlight={false}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem", marginBottom: "0.75rem" }}>
          <h2 className="card-h" style={{ margin: 0 }}>1. System Overview</h2>
          <Link to="/system-status" className="text-link-strong" style={{ fontSize: "0.82rem" }}>
            Full System Monitor →
          </Link>
        </div>
        <div className="workspace-stats-grid" style={{ marginBottom: 0 }}>
          <div className="highlight-row">
            <span>AI Model Status</span>
            <StatusBadge tone={modelReady ? "success" : "danger"}>
              {modelReady ? "Ready (CPU)" : "Degraded"}
            </StatusBadge>
          </div>
          <div className="highlight-row">
            <span>Backend Status</span>
            <StatusBadge tone={health ? "success" : "danger"}>
              {health ? "API Online" : "Offline"}
            </StatusBadge>
          </div>
          <div className="highlight-row">
            <span>Database Status</span>
            <StatusBadge tone={summary?.database_status === "connected" ? "success" : "danger"}>
              {summary?.database_status === "connected" ? "Connected" : "Degraded"}
            </StatusBadge>
          </div>
          <div className="highlight-row">
            <span>Model Version</span>
            <strong className="tabular-nums" style={{ fontSize: "0.78rem" }}>
              {health?.active_params_m?.toFixed(4) ?? "0.0856"}M &bull; {health?.cpu_mean_ms?.toFixed(2) ?? "1.58"} ms
            </strong>
          </div>
        </div>
      </SaasCard>

      {/* 2. Clinical Activity */}
      <section style={{ marginTop: "1.25rem" }} aria-label="Clinical Activity">
        <div className="workspace-stats-grid">
          <MetricCard
            label="Patients (Today / Total)"
            value={
              <>
                {summary?.today_patients ?? 0}{" "}
                <span style={{ fontSize: "0.95rem", color: "#64748b", fontWeight: 600 }}>
                  / {summary?.total_patients ?? 0}
                </span>
              </>
            }
            subtext="De-identified longitudinal patient records"
            tone="info"
          />
          <MetricCard
            label="Clinical Cases (Today / Total)"
            value={
              <>
                {summary?.today_cases ?? 0}{" "}
                <span style={{ fontSize: "0.95rem", color: "#64748b", fontWeight: 600 }}>
                  / {summary?.total_cases ?? 0}
                </span>
              </>
            }
            subtext={`${(summary?.analyzed_cases ?? 0) + (summary?.reviewed_cases ?? 0)} analyzed (${summary?.reviewed_cases ?? 0} reviewed)`}
            tone="neutral"
          />
          <MetricCard
            label="Diagnostic Reports"
            value={
              <>
                {summary?.today_reports ?? 0}{" "}
                <span style={{ fontSize: "0.95rem", color: "#64748b", fontWeight: 600 }}>
                  / {summary?.total_reports ?? 0}
                </span>
              </>
            }
            subtext="Stored explainable predictions & PDF summaries"
            tone="success"
          />
          <MetricCard
            label="Active Modalities Policy"
            value="1–7 Flexible"
            subtext="Missing inputs masked to 0.00% weight"
            tone="info"
          />
        </div>
      </section>

      {/* 3. Quick Actions */}
      <div className="workspace-stats-grid" style={{ marginBottom: "1.25rem" }}>
        <Link to="/analyze" className="saas-card quick-action-card">
          <StatusBadge tone="info">AI Pipeline</StatusBadge>
          <div style={{ fontWeight: 700, fontSize: "0.95rem", marginTop: "0.45rem" }}>New Analysis →</div>
          <div style={{ fontSize: "0.8rem", color: "#64748b", marginTop: "0.2rem" }}>
            Run real multimodal inference or load any synthetic demo case.
          </div>
        </Link>
        <Link to="/patients" className="saas-card quick-action-card">
          <StatusBadge tone="neutral">Registry</StatusBadge>
          <div style={{ fontWeight: 700, fontSize: "0.95rem", marginTop: "0.45rem" }}>Patients →</div>
          <div style={{ fontSize: "0.8rem", color: "#64748b", marginTop: "0.2rem" }}>
            Register de-identified patients and browse longitudinal history.
          </div>
        </Link>
        <Link to="/reports" className="saas-card quick-action-card">
          <StatusBadge tone="success">Audit &amp; PDF</StatusBadge>
          <div style={{ fontWeight: 700, fontSize: "0.95rem", marginTop: "0.45rem" }}>Reports →</div>
          <div style={{ fontSize: "0.8rem", color: "#64748b", marginTop: "0.2rem" }}>
            Inspect Explainability views and download 2-page PDF reports.
          </div>
        </Link>
        <Link to="/research" className="saas-card quick-action-card">
          <StatusBadge tone="info">Benchmarks</StatusBadge>
          <div style={{ fontWeight: 700, fontSize: "0.95rem", marginTop: "0.45rem" }}>Research →</div>
          <div style={{ fontSize: "0.8rem", color: "#64748b", marginTop: "0.2rem" }}>
            Review frozen 5-fold CV ablations, calibration &amp; DeLong stats.
          </div>
        </Link>
        <button
          type="button"
          className="saas-card quick-action-card"
          style={{ textAlign: "left", cursor: "pointer" }}
          disabled={launchingResearchDemo}
          onClick={() => void launchResearchDemo()}
        >
          <StatusBadge tone="warning">Interview / Public Showcase</StatusBadge>
          <div style={{ fontWeight: 700, fontSize: "0.95rem", marginTop: "0.45rem" }}>
            {launchingResearchDemo ? "Running Research Demo..." : "Launch Research Demo →"}
          </div>
          <div style={{ fontSize: "0.8rem", color: "#64748b", marginTop: "0.2rem" }}>
            One-click run of Patient G (5-masked rescue + Tier 3 MC Triage) with full XAI &amp; PDF.
          </div>
        </button>
      </div>

      {/* 4. Stored Analytics & Verified AI Performance Snapshot */}
      <div className="patients-split-grid" style={{ marginBottom: "1.25rem" }}>
        <DataVizCard
          title="3. AI Performance Snapshot"
          subtitle="Verified figures directly loaded from frozen research CSVs."
          badge={<Link to="/research" className="btn btn-xs">Explore Research →</Link>}
        >
          <div style={{ display: "grid", gap: "0.65rem", fontSize: "0.84rem" }}>
            <div className="highlight-row">
              <span>5-Fold TCGA T-Stage CV AUC (PCA-16)</span>
              <strong className="tabular-nums">{proposedCv ? String(proposedCv.cv_roc_auc_mean_sd) : "—"}</strong>
            </div>
            <div className="highlight-row">
              <span>Clean BUSI Ultrasound Expert AUC (n=116)</span>
              <strong className="tabular-nums">{busiClean ? Number(busiClean.roc_auc).toFixed(4) : "—"}</strong>
            </div>
            <div className="highlight-row">
              <span>Val-Fit Temperature Scaled ECE</span>
              <strong className="tabular-nums">
                {scaledCal ? `${Number(scaledCal.ece).toFixed(4)} (Brier ${Number(scaledCal.brier_score).toFixed(4)})` : "—"}
              </strong>
            </div>
            <div className="highlight-row">
              <span>Faithful XAI Top-Cue Probability Shift</span>
              <strong className="tabular-nums">
                {faithMax ? `${Number(faithMax.mean_abs_delta_p).toFixed(4)} (${faithMax.decision_flip_rate_pct}% flips)` : "—"}
              </strong>
            </div>
          </div>
        </DataVizCard>

        <DataVizCard
          title="4. Clinical Outcome Distribution"
          subtitle="Aggregated strictly from your stored diagnostic reports."
        >
          {(!summary || summary.total_reports === 0) ? (
            <EmptyState
              title="No Diagnostic Reports Stored"
              description="Create a case and run AI analysis to populate real class and triage breakdown charts."
              action={<Link to="/analyze" className="btn btn-navy btn-xs">Run First Analysis →</Link>}
            />
          ) : (
            <div style={{ display: "grid", gap: "0.85rem" }}>
              <div>
                <div className="section-overline" style={{ marginTop: 0 }}>By Predicted Class</div>
                {predictionEntries.map(([label, cnt]) => (
                  <div key={label} className="attention-bar-row" style={{ marginTop: "0.35rem" }}>
                    <span style={{ fontWeight: 600 }}>{label}</span>
                    <div className="attention-track">
                      <div
                        className="attention-fill"
                        style={{ width: `${Math.round((cnt / summary.total_reports) * 100)}%`, background: "#0f172a" }}
                      />
                    </div>
                    <span className="tabular-nums" style={{ textAlign: "right", fontWeight: 700 }}>
                      {cnt} ({Math.round((cnt / summary.total_reports) * 100)}%)
                    </span>
                  </div>
                ))}
              </div>
              <div>
                <div className="section-overline">By Clinical Triage Tier</div>
                {triageEntries.map(([tier, cnt]) => (
                  <div key={tier} className="attention-bar-row" style={{ marginTop: "0.35rem" }}>
                    <span style={{ fontWeight: 600 }}>{tier}</span>
                    <div className="attention-track">
                      <div
                        className="attention-fill"
                        style={{ width: `${Math.round((cnt / summary.total_reports) * 100)}%`, background: "#0284c7" }}
                      />
                    </div>
                    <span className="tabular-nums" style={{ textAlign: "right", fontWeight: 700 }}>
                      {cnt}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </DataVizCard>
      </div>

      {/* 5. Recent Activity Timeline */}
      <DataVizCard
        title="5. Recent Activity Timeline"
        subtitle="Chronological stream of newly registered patients, opened cases, and AI diagnostic reports."
        badge={<Link to="/cases" className="btn btn-xs">Manage Cases →</Link>}
      >
        <WorkflowTimeline
          items={sortedTimeline}
          emptyTitle="Workspace Timeline Empty"
          emptyDescription="Register a patient or open a clinical case to start tracking diagnostic evaluations."
        />
      </DataVizCard>

      {user && (
        <div className="saas-card" style={{ marginTop: "1.25rem", display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem" }}>
          <div style={{ fontSize: "0.85rem", color: "#334155" }}>
            Operator: <strong>{user.name}</strong> ({user.email}) &bull; Role: <strong style={{ textTransform: "capitalize" }}>{user.role}</strong>
          </div>
          <div style={{ display: "flex", gap: "0.5rem" }}>
            <Link to="/profile" className="btn btn-xs">Profile Settings</Link>
            <button type="button" className="btn btn-xs" onClick={() => void logout()}>
              Sign Out
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
