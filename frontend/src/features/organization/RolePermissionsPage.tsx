import { useCallback, useEffect, useState } from "react";
import { PageSkeleton, RetryableError } from "../../components/ErrorBoundary";
import { SaasCard, StatusBadge } from "../../components/ui";
import { useAuth } from "../../hooks/useAuth";
import { useToast } from "../../hooks/useToast";
import { fetchPermissionsMatrix, updateRolePermissions } from "../../services/api";
import type { PermissionMatrixResponse } from "../../types";

export function RolePermissionsPage() {
  const { user } = useAuth();
  const { showToast } = useToast();
  const [matrix, setMatrix] = useState<PermissionMatrixResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [savingRole, setSavingRole] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const canEdit =
    user?.role === "super_admin" ||
    user?.role === "org_admin" ||
    user?.role === "admin" ||
    Boolean(user?.permissions?.includes("MANAGE_PERMISSIONS"));

  const load = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      setMatrix(await fetchPermissionsMatrix());
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load role permission matrix.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const togglePermission = async (role: string, perm: string) => {
    if (!matrix || !canEdit || role === "super_admin") return;
    const current = new Set(matrix.roles[role] ?? []);
    if (current.has(perm)) {
      current.delete(perm);
    } else {
      current.add(perm);
    }
    const nextList = Array.from(current).sort();
    setSavingRole(role);
    try {
      await updateRolePermissions(role, nextList);
      setMatrix((prev) => (prev ? { ...prev, roles: { ...prev.roles, [role]: nextList } } : prev));
      showToast(`Updated ${perm} for ${role}.`, "success");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Failed to update permission.", "error");
    } finally {
      setSavingRole(null);
    }
  };

  const orderedRoles = ["super_admin", "org_admin", "admin", "doctor", "radiologist", "researcher", "nurse", "demo_user", "guest"];

  return (
    <div className="saas-section" style={{ display: "flex", flexDirection: "column", gap: "1.2rem" }}>
      <header>
        <span className="tech-pill" style={{ marginBottom: "0.45rem" }}>Backend-Enforced RBAC Matrix</span>
        <h1 style={{ margin: 0, fontSize: "1.75rem", fontWeight: 800, color: "#0f172a" }}>Healthcare Roles &amp; Permissions</h1>
        <p className="card-sub" style={{ marginTop: "0.25rem", marginBottom: 0 }}>
          Granular capability controls validated server-side across patient access, AI execution, case review, notes, and audits.
        </p>
      </header>

      {loading && !matrix && <PageSkeleton cards={3} />}
      {errorMsg && <RetryableError message={errorMsg} onRetry={() => void load()} />}

      {matrix && (
        <>
          <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(230px, 1fr))", gap: "0.75rem" }}>
            {orderedRoles.map((r) => (
              <div key={r} className="saas-card stat-mini-card">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <strong style={{ textTransform: "uppercase", fontSize: "0.82rem" }}>{r.replace("_", " ")}</strong>
                  <StatusBadge tone={r.includes("admin") ? "warning" : "info"}>
                    {(matrix.roles[r] ?? []).length} perms
                  </StatusBadge>
                </div>
                <div style={{ fontSize: "0.76rem", color: "#475569", marginTop: "0.35rem" }}>
                  {matrix.role_descriptions[r] ?? ""}
                </div>
              </div>
            ))}
          </div>

          <SaasCard>
            <h2 className="card-h" style={{ marginBottom: "0.75rem" }}>
              Interactive Permission Matrix {savingRole ? `(Saving ${savingRole}...)` : ""}
            </h2>
            <div className="table-scroll">
              <table className="saas-table">
                <thead>
                  <tr>
                    <th>Permission</th>
                    {orderedRoles.map((r) => (
                      <th key={r} style={{ fontSize: "0.72rem", textAlign: "center" }}>{r}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {matrix.all_permissions.map((perm) => (
                    <tr key={perm}>
                      <td><code>{perm}</code></td>
                      {orderedRoles.map((r) => {
                        const granted = (matrix.roles[r] ?? []).includes(perm);
                        return (
                          <td key={`${r}-${perm}`} style={{ textAlign: "center" }}>
                            <input
                              type="checkbox"
                              checked={granted}
                              disabled={!canEdit || r === "super_admin"}
                              aria-label={`${perm} for ${r}`}
                              onChange={() => void togglePermission(r, perm)}
                            />
                          </td>
                        );
                      })}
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
