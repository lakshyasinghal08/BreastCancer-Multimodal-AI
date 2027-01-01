import { useState, type FormEvent } from "react";
import { Link, useNavigate } from "react-router-dom";
import { useAuth } from "../hooks/useAuth";
import type { UserRole } from "../types";

export function RegisterPage() {
  const { register } = useAuth();
  const navigate = useNavigate();

  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [role, setRole] = useState<UserRole>("doctor");
  const [organizationName, setOrganizationName] = useState("");
  const [hospitalCode, setHospitalCode] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);
    if (name.trim().length < 2) {
      setErrorMsg("Full name must be at least 2 characters.");
      return;
    }
    if (password.length < 8) {
      setErrorMsg("Password must be at least 8 characters long.");
      return;
    }
    setSubmitting(true);
    try {
      await register({
        name: name.trim(),
        email: email.trim(),
        password,
        role,
        organization_name: organizationName.trim() || undefined,
        hospital_code: hospitalCode.trim().toUpperCase() || undefined,
      });
      navigate("/workspace", { replace: true });
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Registration failed.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="auth-shell">
      <div className="saas-card auth-card">
        <div className="hero-pill" style={{ marginBottom: "0.75rem" }}>
          New Operator Onboarding
        </div>
        <h1 className="auth-title">Create MammoSense Account</h1>
        <p className="card-sub">
          Register a role-scoped account to manage patient cases and store real PyTorch diagnostic reports.
        </p>

        {errorMsg && (
          <div className="error-panel" role="alert" style={{ marginBottom: "1rem" }}>
            <span>{errorMsg}</span>
          </div>
        )}

        <form onSubmit={(e) => void handleSubmit(e)}>
          <div className="form-group">
            <label htmlFor="reg-name" className="form-label">
              Full Name
            </label>
            <input
              id="reg-name"
              type="text"
              autoComplete="name"
              className="input-field"
              placeholder="Dr. A. Sharma"
              value={name}
              onChange={(e) => setName(e.target.value)}
              required
            />
          </div>

          <div className="form-group">
            <label htmlFor="reg-email" className="form-label">
              Work Email
            </label>
            <input
              id="reg-email"
              type="email"
              autoComplete="email"
              className="input-field"
              placeholder="doctor@hospital.org"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              required
            />
          </div>

          <div className="form-group">
            <label htmlFor="reg-role" className="form-label">
              Healthcare Role
            </label>
            <select
              id="reg-role"
              className="select-field"
              value={role}
              onChange={(e) => setRole(e.target.value as UserRole)}
            >
              <option value="doctor">Doctor (Attending Oncologist / Clinician)</option>
              <option value="radiologist">Radiologist (Imaging Specialist)</option>
              <option value="researcher">Researcher (Anonymized Validation)</option>
              <option value="nurse">Nurse / Care Assistant</option>
              <option value="org_admin">Organization Admin (Hospital Lead)</option>
              <option value="admin">Workspace Admin</option>
              <option value="demo_user">Demo User (Read-Only)</option>
            </select>
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1.4fr 1fr", gap: "0.65rem" }}>
            <div className="form-group">
              <label htmlFor="reg-org" className="form-label">
                Hospital / Organization (Optional)
              </label>
              <input
                id="reg-org"
                type="text"
                className="input-field"
                placeholder="e.g., Metro Oncology Hospital"
                value={organizationName}
                onChange={(e) => setOrganizationName(e.target.value)}
              />
            </div>
            <div className="form-group">
              <label htmlFor="reg-code" className="form-label">
                Hospital Code (Opt)
              </label>
              <input
                id="reg-code"
                type="text"
                className="input-field"
                placeholder="METRO-01"
                value={hospitalCode}
                onChange={(e) => setHospitalCode(e.target.value)}
              />
            </div>
          </div>

          <div className="form-group">
            <label htmlFor="reg-password" className="form-label">
              Password
            </label>
            <input
              id="reg-password"
              type="password"
              autoComplete="new-password"
              className="input-field"
              placeholder="Minimum 8 characters"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              required
            />
          </div>

          <button
            type="submit"
            className="btn-primary-nav"
            style={{ width: "100%", marginTop: "0.5rem" }}
            disabled={submitting}
          >
            {submitting ? "Creating Account..." : "Create Clinical Account"}
          </button>
        </form>

        <div className="auth-footer-link">
          Already registered?{" "}
          <Link to="/login" className="text-link-strong">
            Sign in instead
          </Link>
        </div>
      </div>
    </div>
  );
}
