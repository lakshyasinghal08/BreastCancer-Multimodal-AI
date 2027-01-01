import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { PageSkeleton, RetryableError } from "../components/ErrorBoundary";
import { SaasCard, StatusBadge } from "../components/ui";
import { useAuth } from "../hooks/useAuth";
import { useToast } from "../hooks/useToast";
import { fetchMLOpsRegistry, previewMLOpsSwitch } from "../services/api";
import type { MLOpsRegistryResponse, MLOpsSwitchPreviewResponse } from "../types";

export function MLOpsPage() {
  const { user } = useAuth();
  const { showToast } = useToast();
  const [registry, setRegistry] = useState<MLOpsRegistryResponse | null>(null);
  const [preview, setPreview] = useState<MLOpsSwitchPreviewResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      setRegistry(await fetchMLOpsRegistry());
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load MLOps model registry.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const handlePreviewSwitch = async (targetId: string) => {
    try {
      const res = await previewMLOpsSwitch(targetId);
      setPreview(res);
      showToast("Validated target checkpoint hash & promotion readiness.", "info");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Admin role required to validate switch targets.", "error");
    }
  };

  return (
    <div className="saas-section" style={{ display: "flex", flexDirection: "column", gap: "1.2rem" }}>
      <header style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-end", flexWrap: "wrap", gap: "1rem" }}>
        <div>
          <span className="tech-pill" style={{ marginBottom: "0.45rem" }}>
            Module 5 — MLOps Artifact Governance &amp; Cryptographic Registry
          </span>
          <h1 style={{ margin: 0, fontSize: "1.8rem", fontWeight: 800, letterSpacing: "-0.025em", color: "#0f172a" }}>
            MLOps Model Registry &amp; Lineage
          </h1>
          <p className="card-sub" style={{ marginTop: "0.3rem", marginBottom: 0 }}>
            Inspect frozen production weights, SHA-256 checksums, input tensor contracts, output classes, dataset lineage, and blue/green promotion readiness.
          </p>
        </div>

        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
          <Link to="/system-status" className="btn btn-xs">System Status</Link>
          <Link to="/research-dashboard" className="btn btn-xs">Research Dashboard</Link>
        </div>
      </header>

      {loading && !registry && <PageSkeleton cards={4} />}
      {errorMsg && <RetryableError message={errorMsg} onRetry={() => void load()} />}

      {registry && (
        <>
          <SaasCard>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem" }}>
              <div>
                <div style={{ fontSize: "0.72rem", fontWeight: 700, color: "#64748b", textTransform: "uppercase" }}>
                  Active Production Checkpoint
                </div>
                <div style={{ fontSize: "1.18rem", fontWeight: 800, color: "#0f172a", marginTop: "0.2rem" }}>
                  {registry.active_model_name}
                </div>
                <div style={{ fontSize: "0.8rem", color: "#475569", marginTop: "0.25rem" }}>
                  {registry.framework_version} &bull; Device: <strong>{registry.device.toUpperCase()}</strong> &bull; Dataset: {registry.dataset_version}
                </div>
              </div>
              <StatusBadge tone="success">Frozen &amp; SHA-256 Verified</StatusBadge>
            </div>
            <p style={{ margin: "0.75rem 0 0", fontSize: "0.8rem", color: "#475569", background: "#f8fafc", padding: "0.6rem 0.85rem", borderRadius: 8, border: "1px solid #e2e8f0" }}>
              {registry.switching_architecture_note}
            </p>
          </SaasCard>

          {preview && (
            <SaasCard>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
                <strong>Promotion Validation Preview ({preview.requested_model_id})</strong>
                <StatusBadge tone={preview.valid_target ? "info" : "warning"}>
                  {preview.valid_target ? "Compatible Multimodal Architecture" : "Unimodal Expert"}
                </StatusBadge>
              </div>
              <p style={{ margin: "0.45rem 0 0", fontSize: "0.82rem", color: "#334155" }}>{preview.message}</p>
            </SaasCard>
          )}

          <SaasCard>
            <h2 className="card-h" style={{ marginBottom: "0.75rem" }}>Registered Checkpoints ({registry.models.length})</h2>
            <div className="table-scroll">
              <table className="saas-table tabular-nums">
                <thead>
                  <tr>
                    <th>Model / Category</th>
                    <th>Version &amp; Date</th>
                    <th>SHA-256 Checksum</th>
                    <th>Input Shape</th>
                    <th>Output Classes</th>
                    <th>Params / Memory</th>
                    <th>Latency / AUC</th>
                    {user?.role === "admin" && <th>Action</th>}
                  </tr>
                </thead>
                <tbody>
                  {registry.models.map((m) => (
                    <tr key={m.model_id} style={{ background: m.is_active ? "#f0f9ff" : undefined }}>
                      <td>
                        <div style={{ fontWeight: 700, color: "#0f172a" }}>
                          {m.display_name} {m.is_active && <StatusBadge tone="success">Active</StatusBadge>}
                        </div>
                        <div style={{ fontSize: "0.73rem", color: "#64748b" }}>{m.category}</div>
                      </td>
                      <td>
                        <div><code>{m.version}</code></div>
                        <div style={{ fontSize: "0.72rem", color: "#64748b" }}>{new Date(m.saved_at_utc).toLocaleDateString()}</div>
                      </td>
                      <td>
                        <code title={m.sha256_hash}>{m.sha256_hash.slice(0, 14)}&hellip;</code>
                      </td>
                      <td style={{ maxWidth: 210, fontSize: "0.76rem" }}>{m.input_shape}</td>
                      <td style={{ maxWidth: 190, fontSize: "0.75rem" }}>{m.output_classes.join(", ")}</td>
                      <td>
                        <div>{m.parameter_count != null ? m.parameter_count.toLocaleString() : "—"}</div>
                        <div style={{ fontSize: "0.72rem", color: "#64748b" }}>{m.memory_mb.toFixed(3)} MB</div>
                      </td>
                      <td>
                        <div>{m.cpu_mean_latency_ms != null ? `${m.cpu_mean_latency_ms.toFixed(2)} ms` : "—"}</div>
                        <div style={{ fontSize: "0.72rem", color: "#0f4c81" }}>{m.evaluated_auc ? `AUC ${m.evaluated_auc}` : ""}</div>
                      </td>
                      {user?.role === "admin" && (
                        <td>
                          <button
                            type="button"
                            className="btn btn-xs"
                            onClick={() => void handlePreviewSwitch(m.model_id)}
                          >
                            Validate Target
                          </button>
                        </td>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </SaasCard>
        </>
      )}
    </div>
  );
}
