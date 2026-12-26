import type { ReactNode } from "react";
import { Link, NavLink, useNavigate } from "react-router-dom";
import type { HealthResponse } from "../types";

export function Layout({
  health,
  healthError,
  onRetryHealth,
  children,
}: {
  health: HealthResponse | null;
  healthError: string | null;
  onRetryHealth: () => void;
  children: ReactNode;
}) {
  const navigate = useNavigate();

  return (
    <div className="app-shell">
      {/* Persistent Top Header */}
      <header className="site-header">
        <div className="header-container">
          <Link to="/" className="brand-link" aria-label="MammoSense Home">
            <div className="brand-icon" aria-hidden="true">
              <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#ffffff" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                <path d="M3 12h4l3-7 4 14 3-7h4" />
              </svg>
            </div>
            <div>
              <div className="brand-title">MammoSense</div>
              <div className="brand-tagline">
                Missing-Modality-Resilient Breast Cancer Decision Support
              </div>
            </div>
          </Link>

          <nav className="header-nav" aria-label="Primary Navigation">
            <NavLink to="/" end className={({ isActive }) => `nav-item ${isActive ? "active" : ""}`}>
              Home
            </NavLink>
            <NavLink to="/analyze" className={({ isActive }) => `nav-item ${isActive ? "active" : ""}`}>
              Analyze Case
            </NavLink>
            <NavLink to="/research" className={({ isActive }) => `nav-item ${isActive ? "active" : ""}`}>
              Research
            </NavLink>
            <NavLink to="/architecture" className={({ isActive }) => `nav-item ${isActive ? "active" : ""}`}>
              Architecture
            </NavLink>
          </nav>

          <div className="header-actions">
            {health ? (
              <span className="status-pill online" title={`Device: ${health.device.toUpperCase()}`}>
                <span className="status-dot" />
                API Online
              </span>
            ) : (
              <button
                type="button"
                className="status-pill offline"
                style={{ cursor: "pointer" }}
                onClick={onRetryHealth}
                title={healthError ?? "Click to retry /health"}
              >
                <span className="status-dot" />
                API Offline (Retry)
              </button>
            )}
            <button
              type="button"
              className="btn btn-navy"
              onClick={() => navigate("/analyze")}
            >
              Launch Analysis
            </button>
          </div>
        </div>
      </header>

      {/* Route Viewport */}
      <main className="site-main">{children}</main>

      {/* Persistent Footer */}
      <footer className="site-footer">
        <div className="footer-inner">
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: "0.55rem", marginBottom: "0.5rem" }}>
              <div className="brand-icon" style={{ width: 28, height: 28, borderRadius: 7 }} aria-hidden="true">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#ffffff" strokeWidth="2.3" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M3 12h4l3-7 4 14 3-7h4" />
                </svg>
              </div>
              <strong style={{ fontSize: "0.96rem", color: "#0f172a" }}>MammoSense</strong>
            </div>
            <p style={{ margin: 0, fontSize: "0.82rem", color: "#475569", maxWidth: "340px" }}>
              Missing-Modality-Resilient Breast Cancer Decision Support. Explainable, lightweight, and clinically calibrated across incomplete multimodal records.
            </p>
          </div>

          <div>
            <div className="footer-heading">Platform Navigation</div>
            <div className="footer-links">
              <Link to="/">Home Overview</Link>
              <Link to="/analyze">Analyze Patient Case</Link>
              <Link to="/research">Research &amp; Validation</Link>
              <Link to="/architecture">Architecture &amp; System</Link>
            </div>
          </div>

          <div>
            <div className="footer-heading">Clinical Safety Notice</div>
            <div className="footer-safety-box">
              <strong>Research decision-support prototype only.</strong> Not approved for standalone clinical diagnosis. All outputs require verification by certified clinicians.
            </div>
          </div>
        </div>

        <div className="footer-bottom">
          <div>
            Built by <strong>Lakshya Singhal</strong> (B.Tech AI &amp; Data Science) &middot;{" "}
            <a
              href="https://github.com/lakshyasinghal08"
              target="_blank"
              rel="noreferrer"
              style={{ color: "#0f2942", fontWeight: 600 }}
            >
              github.com/lakshyasinghal08
            </a>
          </div>
          <div>&copy; 2026 MammoSense</div>
        </div>
      </footer>
    </div>
  );
}
