import { useCallback, useEffect, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import { PageSkeleton, RetryableError } from "../../components/ErrorBoundary";
import { SaasCard, StatusBadge } from "../../components/ui";
import { useAuth } from "../../hooks/useAuth";
import { useToast } from "../../hooks/useToast";
import { createOrganization, fetchOrganizations, updateOrganization } from "../../services/api";
import type { OrganizationSummary } from "../../types";

export function OrganizationDashboardPage() {
  const { user } = useAuth();
  const { showToast } = useToast();
  const [orgs, setOrgs] = useState<OrganizationSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [showCreate, setShowCreate] = useState(false);

  const [name, setName] = useState("");
  const [hospitalCode, setHospitalCode] = useState("");
  const [orgType, setOrgType] = useState("hospital");
  const [address, setAddress] = useState("");
  const [contactInfo, setContactInfo] = useState("");
  const [submitting, setSubmitting] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      setOrgs(await fetchOrganizations());
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load organizations.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const canCreateOrg =
    user?.role === "super_admin" ||
    user?.role === "org_admin" ||
    user?.role === "admin" ||
    Boolean(user?.permissions?.includes("MANAGE_ORGANIZATIONS"));

  const handleCreate = async (e: FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    try {
      await createOrganization({
        name: name.trim(),
        hospital_code: hospitalCode.trim().toUpperCase(),
        org_type: orgType,
        address: address.trim() || undefined,
        contact_info: contactInfo.trim() || undefined,
      });
      setName("");
      setHospitalCode("");
      setAddress("");
      setContactInfo("");
      setShowCreate(false);
      await load();
      showToast("Created new hospital organization with default departments.", "success");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Organization creation failed.", "error");
    } finally {
      setSubmitting(false);
    }
  };

  const handleStatusToggle = async (org: OrganizationSummary, status: string) => {
    try {
      await updateOrganization(org.id, { status });
      await load();
      showToast(`Updated ${org.name} status to ${status}.`, "success");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Status update failed.", "error");
    }
  };

  const primaryOrg = orgs[0];

  return (
    <div className="saas-section" style={{ display: "flex", flexDirection: "column", gap: "1.2rem" }}>
      <header style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-end", flexWrap: "wrap", gap: "1rem" }}>
        <div>
          <span className="tech-pill" style={{ marginBottom: "0.45rem" }}>
            Multi-Tenant Hospital Control Plane
          </span>
          <h1 style={{ margin: 0, fontSize: "1.75rem", fontWeight: 800, letterSpacing: "-0.025em", color: "#0f172a" }}>
            Organization Management
          </h1>
          <p className="card-sub" style={{ marginTop: "0.3rem", marginBottom: 0 }}>
            Strict hospital isolation spanning departments, clinicians, patients, clinical cases, and diagnostic reports.
          </p>
        </div>

        <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
          <Link to="/departments" className="btn btn-xs">Departments</Link>
          <Link to="/users" className="btn btn-xs">Staff &amp; Invites</Link>
          <Link to="/roles" className="btn btn-xs">Roles &amp; Permissions</Link>
          <Link to="/audit" className="btn btn-xs">Audit Trail</Link>
          {canCreateOrg && (
            <button type="button" className="btn-primary-nav" onClick={() => setShowCreate((p) => !p)}>
              {showCreate ? "Close" : "+ New Organization"}
            </button>
          )}
        </div>
      </header>

      {loading && orgs.length === 0 && <PageSkeleton cards={3} />}
      {errorMsg && <RetryableError message={errorMsg} onRetry={() => void load()} />}

      {showCreate && canCreateOrg && (
        <SaasCard>
          <h2 className="card-h" style={{ marginBottom: "0.6rem" }}>Provision New Hospital / Institution</h2>
          <form onSubmit={(e) => void handleCreate(e)} style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: "0.85rem" }}>
            <div>
              <label className="form-label" htmlFor="org-name">Organization Name</label>
              <input id="org-name" className="input-field" required value={name} onChange={(e) => setName(e.target.value)} placeholder="Metro Oncology Medical Center" />
            </div>
            <div>
              <label className="form-label" htmlFor="org-code">Hospital Code (Unique)</label>
              <input id="org-code" className="input-field" required value={hospitalCode} onChange={(e) => setHospitalCode(e.target.value)} placeholder="MOMC-01" />
            </div>
            <div>
              <label className="form-label" htmlFor="org-type">Type</label>
              <select id="org-type" className="select-field" value={orgType} onChange={(e) => setOrgType(e.target.value)}>
                <option value="hospital">Hospital</option>
                <option value="clinic">Specialty Clinic</option>
                <option value="research_institute">Research Institute</option>
                <option value="diagnostic_center">Diagnostic Center</option>
              </select>
            </div>
            <div>
              <label className="form-label" htmlFor="org-contact">Contact / Phone</label>
              <input id="org-contact" className="input-field" value={contactInfo} onChange={(e) => setContactInfo(e.target.value)} placeholder="oncology-ops@hospital.org" />
            </div>
            <div style={{ gridColumn: "1 / -1" }}>
              <label className="form-label" htmlFor="org-addr">Address</label>
              <input id="org-addr" className="input-field" value={address} onChange={(e) => setAddress(e.target.value)} placeholder="120 Clinical Way, Oncology Wing" />
            </div>
            <div>
              <button type="submit" className="btn-primary-nav" disabled={submitting}>
                {submitting ? "Provisioning..." : "Create Organization"}
              </button>
            </div>
          </form>
        </SaasCard>
      )}

      {primaryOrg && (
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))", gap: "0.75rem" }}>
          <div className="saas-card stat-mini-card">
            <div className="stat-mini-label">Active Tenant</div>
            <div className="stat-mini-value" style={{ fontSize: "1.05rem" }}>{primaryOrg.hospital_code}</div>
            <div style={{ fontSize: "0.74rem", color: "#64748b" }}>{primaryOrg.name}</div>
          </div>
          <div className="saas-card stat-mini-card">
            <div className="stat-mini-label">Clinicians / Staff</div>
            <div className="stat-mini-value tabular-nums">{primaryOrg.users_count}</div>
          </div>
          <div className="saas-card stat-mini-card">
            <div className="stat-mini-label">Departments</div>
            <div className="stat-mini-value tabular-nums">{primaryOrg.departments_count}</div>
          </div>
          <div className="saas-card stat-mini-card">
            <div className="stat-mini-label">Patients</div>
            <div className="stat-mini-value tabular-nums">{primaryOrg.patients_count}</div>
          </div>
          <div className="saas-card stat-mini-card">
            <div className="stat-mini-label">Cases / Reports</div>
            <div className="stat-mini-value tabular-nums">{primaryOrg.cases_count} / {primaryOrg.reports_count}</div>
          </div>
        </div>
      )}

      <SaasCard>
        <h2 className="card-h" style={{ marginBottom: "0.7rem" }}>Organizations Directory ({orgs.length})</h2>
        <div className="table-scroll">
          <table className="saas-table tabular-nums">
            <thead>
              <tr>
                <th>Organization</th>
                <th>Code</th>
                <th>Type</th>
                <th>Status</th>
                <th>Users</th>
                <th>Depts</th>
                <th>Patients</th>
                <th>Cases</th>
                <th>Reports</th>
                <th>Actions</th>
              </tr>
            </thead>
            <tbody>
              {orgs.length === 0 ? (
                <tr><td colSpan={10}>No organizations found.</td></tr>
              ) : (
                orgs.map((o) => (
                  <tr key={o.id}>
                    <td>
                      <strong>{o.name}</strong>
                      {o.address && <div style={{ fontSize: "0.73rem", color: "#64748b" }}>{o.address}</div>}
                    </td>
                    <td><code>{o.hospital_code}</code></td>
                    <td>{o.org_type}</td>
                    <td>
                      <StatusBadge tone={o.status === "active" ? "success" : o.status === "suspended" ? "danger" : "warning"}>
                        {o.status}
                      </StatusBadge>
                    </td>
                    <td>{o.users_count}</td>
                    <td>{o.departments_count}</td>
                    <td>{o.patients_count}</td>
                    <td>{o.cases_count}</td>
                    <td>{o.reports_count}</td>
                    <td>
                      {canCreateOrg ? (
                        <select
                          aria-label={`Change status for ${o.name}`}
                          className="select-field"
                          style={{ width: "auto", marginBottom: 0, padding: "0.2rem 0.45rem", fontSize: "0.75rem" }}
                          value={o.status}
                          onChange={(e) => void handleStatusToggle(o, e.target.value)}
                        >
                          <option value="active">Active</option>
                          <option value="inactive">Inactive</option>
                          <option value="suspended">Suspended</option>
                        </select>
                      ) : (
                        "—"
                      )}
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
