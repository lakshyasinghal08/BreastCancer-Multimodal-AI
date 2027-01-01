import { useCallback, useEffect, useState, type FormEvent } from "react";
import { PageSkeleton, RetryableError } from "../../components/ErrorBoundary";
import { SaasCard, StatusBadge } from "../../components/ui";
import { useAuth } from "../../hooks/useAuth";
import { useToast } from "../../hooks/useToast";
import { fetchDepartments, fetchOrganizationUsers, inviteOrganizationUser } from "../../services/api";
import type { DepartmentSummary, OrganizationUserItem } from "../../types";

export function UserManagementPage() {
  const { user } = useAuth();
  const { showToast } = useToast();
  const [users, setUsers] = useState<OrganizationUserItem[]>([]);
  const [depts, setDepts] = useState<DepartmentSummary[]>([]);
  const [search, setSearch] = useState("");
  const [roleFilter, setRoleFilter] = useState("");
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("DoctorPass123!");
  const [role, setRole] = useState("doctor");
  const [departmentId, setDepartmentId] = useState("");
  const [inviting, setInviting] = useState(false);

  const canInvite =
    user?.role === "super_admin" ||
    user?.role === "org_admin" ||
    user?.role === "admin" ||
    Boolean(user?.permissions?.includes("MANAGE_USERS"));

  const load = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const [uRows, dRows] = await Promise.all([fetchOrganizationUsers(), fetchDepartments()]);
      setUsers(uRows);
      setDepts(dRows);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load organization users.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const handleInvite = async (e: FormEvent) => {
    e.preventDefault();
    setInviting(true);
    try {
      await inviteOrganizationUser({
        name: name.trim(),
        email: email.trim(),
        password,
        role,
        department_id: departmentId || undefined,
      });
      setName("");
      setEmail("");
      await load();
      showToast("Invited clinical operator to your organization.", "success");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Failed to invite user.", "error");
    } finally {
      setInviting(false);
    }
  };

  const filtered = users.filter((u) => {
    if (roleFilter && u.role !== roleFilter) return false;
    if (search.trim()) {
      const q = search.trim().toLowerCase();
      return u.name.toLowerCase().includes(q) || u.email.toLowerCase().includes(q) || u.role.toLowerCase().includes(q);
    }
    return true;
  });

  return (
    <div className="saas-section" style={{ display: "flex", flexDirection: "column", gap: "1.2rem" }}>
      <header>
        <span className="tech-pill" style={{ marginBottom: "0.45rem" }}>Hospital Staff Directory</span>
        <h1 style={{ margin: 0, fontSize: "1.75rem", fontWeight: 800, color: "#0f172a" }}>User Management &amp; Invitations</h1>
        <p className="card-sub" style={{ marginTop: "0.25rem", marginBottom: 0 }}>
          Onboard attending doctors, radiologists, nurses, and researchers scoped strictly to your hospital tenant.
        </p>
      </header>

      {loading && users.length === 0 && <PageSkeleton cards={3} />}
      {errorMsg && <RetryableError message={errorMsg} onRetry={() => void load()} />}

      {canInvite && (
        <SaasCard>
          <h2 className="card-h" style={{ marginBottom: "0.6rem" }}>Invite Organization Member</h2>
          <form onSubmit={(e) => void handleInvite(e)} style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(190px, 1fr))", gap: "0.85rem", alignItems: "end" }}>
            <div>
              <label className="form-label" htmlFor="inv-name">Full Name</label>
              <input id="inv-name" className="input-field" required value={name} onChange={(e) => setName(e.target.value)} placeholder="Dr. Elena Vance" />
            </div>
            <div>
              <label className="form-label" htmlFor="inv-email">Work Email</label>
              <input id="inv-email" type="email" className="input-field" required value={email} onChange={(e) => setEmail(e.target.value)} placeholder="elena.vance@hospital.org" />
            </div>
            <div>
              <label className="form-label" htmlFor="inv-pass">Initial Password</label>
              <input id="inv-pass" type="text" className="input-field" required value={password} onChange={(e) => setPassword(e.target.value)} />
            </div>
            <div>
              <label className="form-label" htmlFor="inv-role">Healthcare Role</label>
              <select id="inv-role" className="select-field" value={role} onChange={(e) => setRole(e.target.value)}>
                <option value="doctor">Doctor / Oncologist</option>
                <option value="radiologist">Radiologist</option>
                <option value="researcher">Researcher</option>
                <option value="nurse">Nurse / Care Assistant</option>
                <option value="org_admin">Organization Admin</option>
                <option value="demo_user">Demo User (Read-Only)</option>
              </select>
            </div>
            <div>
              <label className="form-label" htmlFor="inv-dept">Department</label>
              <select id="inv-dept" className="select-field" value={departmentId} onChange={(e) => setDepartmentId(e.target.value)}>
                <option value="">-- Unassigned --</option>
                {depts.map((d) => (
                  <option key={d.id} value={d.id}>{d.name}</option>
                ))}
              </select>
            </div>
            <div>
              <button type="submit" className="btn-primary-nav" disabled={inviting}>
                {inviting ? "Inviting..." : "+ Invite User"}
              </button>
            </div>
          </form>
        </SaasCard>
      )}

      <SaasCard>
        <div className="filter-bar" style={{ marginBottom: "0.9rem" }}>
          <input
            type="search"
            className="input-field"
            style={{ maxWidth: "300px" }}
            placeholder="Search staff by name, email, role..."
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
          <select
            className="select-field"
            style={{ width: "auto", minWidth: "165px", marginBottom: 0 }}
            value={roleFilter}
            onChange={(e) => setRoleFilter(e.target.value)}
            aria-label="Filter users by role"
          >
            <option value="">All Roles</option>
            <option value="super_admin">Super Admin</option>
            <option value="org_admin">Org Admin</option>
            <option value="admin">Admin</option>
            <option value="doctor">Doctor</option>
            <option value="radiologist">Radiologist</option>
            <option value="researcher">Researcher</option>
            <option value="nurse">Nurse</option>
          </select>
        </div>

        <div className="table-scroll">
          <table className="saas-table">
            <thead>
              <tr>
                <th>Name</th>
                <th>Email</th>
                <th>Role</th>
                <th>Department</th>
                <th>Status</th>
                <th>Joined</th>
              </tr>
            </thead>
            <tbody>
              {filtered.length === 0 ? (
                <tr><td colSpan={6}>No matching operators in your organization.</td></tr>
              ) : (
                filtered.map((u) => (
                  <tr key={u.id}>
                    <td><strong>{u.name}</strong></td>
                    <td>{u.email}</td>
                    <td>
                      <StatusBadge tone={u.role.includes("admin") ? "warning" : u.role === "radiologist" ? "info" : "success"}>
                        {u.role}
                      </StatusBadge>
                    </td>
                    <td>{u.department_name || "Unassigned"}</td>
                    <td><StatusBadge tone="success">{u.status}</StatusBadge></td>
                    <td>{new Date(u.created_at).toLocaleDateString()}</td>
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
