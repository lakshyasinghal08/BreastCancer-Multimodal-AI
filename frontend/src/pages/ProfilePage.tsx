import { Link, useNavigate } from "react-router-dom";
import { ClinicalSafetyBanner } from "../components/ClinicalSafetyBanner";
import { useAuth } from "../hooks/useAuth";

export function ProfilePage() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();

  if (!user) return null;

  const handleLogout = async () => {
    await logout();
    navigate("/login");
  };

  return (
    <div>
      <div className="workspace-header">
        <div>
          <span className="hero-pill" style={{ marginBottom: "0.4rem" }}>
            Operator Account &amp; Access Control
          </span>
          <h1 style={{ margin: 0, fontSize: "1.7rem", fontWeight: 800, letterSpacing: "-0.025em" }}>
            {user.name}
          </h1>
          <p className="card-sub" style={{ marginTop: "0.25rem", marginBottom: 0 }}>
            Authenticated clinical workspace session ({user.role.toUpperCase()}).
          </p>
        </div>

        <div style={{ display: "flex", gap: "0.55rem", flexWrap: "wrap" }}>
          <Link to="/workspace" className="btn">
            Back to Dashboard
          </Link>
          <button type="button" className="btn btn-navy" onClick={() => void handleLogout()}>
            Sign Out
          </button>
        </div>
      </div>

      <div className="saas-card" style={{ marginBottom: "1.2rem" }}>
        <h2 className="card-h">Account Details</h2>
        <div className="table-scroll">
          <table className="saas-table">
            <tbody>
              <tr>
                <td><strong>Full Name</strong></td>
                <td>{user.name}</td>
                <td><strong>Email</strong></td>
                <td>{user.email}</td>
              </tr>
              <tr>
                <td><strong>Assigned RBAC Role</strong></td>
                <td>
                  <span className="status-badge is-done">{user.role.toUpperCase()}</span>
                </td>
                <td><strong>User ID</strong></td>
                <td><code>{user.id}</code></td>
              </tr>
              <tr>
                <td><strong>Account Created</strong></td>
                <td>{new Date(user.created_at).toLocaleString()}</td>
                <td><strong>Session Token</strong></td>
                <td>Bearer JWT (HS256) Active</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <div className="grid-3" style={{ gap: "1rem", marginBottom: "1.2rem" }}>
        <Link to="/patients" className="saas-card quick-action-card" style={{ textDecoration: "none", color: "inherit" }}>
          <h3 className="card-h">Manage Patients →</h3>
          <p className="card-sub" style={{ marginBottom: 0 }}>Register de-identified patient records scoped to your account.</p>
        </Link>
        <Link to="/cases" className="saas-card quick-action-card" style={{ textDecoration: "none", color: "inherit" }}>
          <h3 className="card-h">Clinical Cases →</h3>
          <p className="card-sub" style={{ marginBottom: 0 }}>Track diagnostic and staging workups across modalities.</p>
        </Link>
        <Link to="/system-status" className="saas-card quick-action-card" style={{ textDecoration: "none", color: "inherit" }}>
          <h3 className="card-h">System Status →</h3>
          <p className="card-sub" style={{ marginBottom: 0 }}>Inspect live backend, database, and model runtime health.</p>
        </Link>
      </div>

      <ClinicalSafetyBanner compact />
    </div>
  );
}
