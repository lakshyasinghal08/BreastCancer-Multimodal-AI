import { useCallback, useEffect, useState, type FormEvent } from "react";
import { PageSkeleton, RetryableError } from "../../components/ErrorBoundary";
import { SaasCard, StatusBadge } from "../../components/ui";
import { useAuth } from "../../hooks/useAuth";
import { useToast } from "../../hooks/useToast";
import {
  assignDepartmentMember,
  createDepartment,
  deleteDepartment,
  fetchDepartments,
  fetchOrganizationUsers,
} from "../../services/api";
import type { DepartmentSummary, OrganizationUserItem } from "../../types";

export function DepartmentsPage() {
  const { user } = useAuth();
  const { showToast } = useToast();
  const [depts, setDepts] = useState<DepartmentSummary[]>([]);
  const [users, setUsers] = useState<OrganizationUserItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [headUserId, setHeadUserId] = useState("");
  const [assignTargets, setAssignTargets] = useState<Record<string, string>>({});

  const canManage =
    user?.role === "super_admin" ||
    user?.role === "org_admin" ||
    user?.role === "admin" ||
    Boolean(user?.permissions?.includes("MANAGE_DEPARTMENTS"));

  const load = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const [dRows, uRows] = await Promise.all([fetchDepartments(), fetchOrganizationUsers()]);
      setDepts(dRows);
      setUsers(uRows);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load departments.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const handleCreate = async (e: FormEvent) => {
    e.preventDefault();
    try {
      await createDepartment({
        name: name.trim(),
        description: description.trim() || undefined,
        head_user_id: headUserId || undefined,
      });
      setName("");
      setDescription("");
      setHeadUserId("");
      await load();
      showToast("Department created.", "success");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Could not create department.", "error");
    }
  };

  const handleAssignMember = async (deptId: string) => {
    const uid = assignTargets[deptId];
    if (!uid) return;
    try {
      await assignDepartmentMember(deptId, uid);
      await load();
      showToast("Assigned staff member to department.", "success");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Assignment failed.", "error");
    }
  };

  const handleDelete = async (deptId: string, deptName: string) => {
    if (!window.confirm(`Remove department "${deptName}"? Existing cases remain preserved.`)) return;
    try {
      await deleteDepartment(deptId);
      await load();
      showToast(`Removed department "${deptName}".`, "info");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Failed to remove department.", "error");
    }
  };

  return (
    <div className="saas-section" style={{ display: "flex", flexDirection: "column", gap: "1.2rem" }}>
      <header>
        <span className="tech-pill" style={{ marginBottom: "0.45rem" }}>Hospital Clinical Units</span>
        <h1 style={{ margin: 0, fontSize: "1.75rem", fontWeight: 800, color: "#0f172a" }}>Department Management</h1>
        <p className="card-sub" style={{ marginTop: "0.25rem", marginBottom: 0 }}>
          Organize Radiology, Oncology, Pathology, and Research units inside your hospital organization.
        </p>
      </header>

      {loading && depts.length === 0 && <PageSkeleton cards={3} />}
      {errorMsg && <RetryableError message={errorMsg} onRetry={() => void load()} />}

      {canManage && (
        <SaasCard>
          <h2 className="card-h" style={{ marginBottom: "0.6rem" }}>Add Clinical Department</h2>
          <form onSubmit={(e) => void handleCreate(e)} style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(210px, 1fr))", gap: "0.85rem", alignItems: "end" }}>
            <div>
              <label className="form-label" htmlFor="dept-name">Department Name</label>
              <input id="dept-name" className="input-field" required value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g., Surgical Oncology" />
            </div>
            <div>
              <label className="form-label" htmlFor="dept-head">Department Head (Optional)</label>
              <select id="dept-head" className="select-field" value={headUserId} onChange={(e) => setHeadUserId(e.target.value)}>
                <option value="">-- Unassigned --</option>
                {users.map((u) => (
                  <option key={u.id} value={u.id}>{u.name} ({u.role})</option>
                ))}
              </select>
            </div>
            <div>
              <label className="form-label" htmlFor="dept-desc">Description</label>
              <input id="dept-desc" className="input-field" value={description} onChange={(e) => setDescription(e.target.value)} placeholder="Breast MRI & interventional staging" />
            </div>
            <div>
              <button type="submit" className="btn-primary-nav">+ Add Department</button>
            </div>
          </form>
        </SaasCard>
      )}

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))", gap: "1rem" }}>
        {depts.map((d) => (
          <SaasCard key={d.id}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "0.5rem" }}>
              <div>
                <h3 style={{ margin: 0, fontSize: "1.05rem", color: "#0f172a" }}>{d.name}</h3>
                <p style={{ margin: "0.25rem 0 0", fontSize: "0.8rem", color: "#64748b" }}>
                  {d.description || "Clinical department workspace"}
                </p>
              </div>
              <StatusBadge tone="info">{d.member_count} staff</StatusBadge>
            </div>

            <div style={{ display: "flex", gap: "1rem", fontSize: "0.78rem", color: "#475569", margin: "0.75rem 0" }}>
              <span>Head: <strong>{d.head_user_name || "Unassigned"}</strong></span>
              <span>Patients: <strong>{d.patient_count}</strong></span>
              <span>Cases: <strong>{d.case_count}</strong></span>
            </div>

            {d.members.length > 0 && (
              <div style={{ display: "flex", flexWrap: "wrap", gap: "0.35rem", marginBottom: "0.75rem" }}>
                {d.members.map((m) => (
                  <span key={m.id} className="tech-pill" style={{ fontSize: "0.72rem" }}>
                    {m.name} ({m.role})
                  </span>
                ))}
              </div>
            )}

            {canManage && (
              <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap", marginTop: "0.5rem", paddingTop: "0.65rem", borderTop: "1px solid #e2e8f0" }}>
                <select
                  aria-label={`Assign member to ${d.name}`}
                  className="select-field"
                  style={{ flex: "1 1 160px", marginBottom: 0, fontSize: "0.78rem" }}
                  value={assignTargets[d.id] || ""}
                  onChange={(e) => setAssignTargets((prev) => ({ ...prev, [d.id]: e.target.value }))}
                >
                  <option value="">Assign clinician/staff...</option>
                  {users.map((u) => (
                    <option key={u.id} value={u.id}>{u.name} ({u.role})</option>
                  ))}
                </select>
                <button type="button" className="btn btn-xs" onClick={() => void handleAssignMember(d.id)}>Assign</button>
                <button type="button" className="btn btn-xs btn-danger" onClick={() => void handleDelete(d.id, d.name)}>Remove</button>
              </div>
            )}
          </SaasCard>
        ))}
      </div>
    </div>
  );
}
