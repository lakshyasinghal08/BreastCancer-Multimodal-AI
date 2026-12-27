import { useState } from "react";
import { Link, NavLink, useNavigate } from "react-router-dom";
import type { HealthResponse } from "../types";

const NAV_LINKS: Array<{ to: string; label: string; end?: boolean }> = [
  { to: "/", label: "Platform", end: true },
  { to: "/analyze", label: "Live Analysis" },
  { to: "/research", label: "Research" },
  { to: "/architecture", label: "Architecture" },
];

export function Navbar({
  health,
  healthError,
  onRetryHealth,
}: {
  health: HealthResponse | null;
  healthError: string | null;
  onRetryHealth: () => void;
}) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const navigate = useNavigate();

  const handleGoAnalyze = () => {
    setMobileOpen(false);
    navigate("/analyze");
  };

  return (
    <header className="saas-navbar">
      <div className="navbar-inner">
        {/* Left: Geometric SVG icon + MammoSense wordmark */}
        <Link
          to="/"
          className="brand-mark-link"
          aria-label="MammoSense Platform"
          onClick={() => setMobileOpen(false)}
        >
          <span className="brand-shield" aria-hidden="true">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#ffffff" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
              <rect x="3" y="3" width="18" height="18" rx="5" />
              <path d="M7 12h2.5l2-4.5 2.5 9 2-4.5H17" />
            </svg>
          </span>
          <span className="brand-wordmark">MammoSense</span>
        </Link>

        {/* Center: Clean single-line links */}
        <nav className="navbar-links" aria-label="Main navigation">
          {NAV_LINKS.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              className={({ isActive }) => `navbar-link ${isActive ? "is-active" : ""}`}
            >
              {item.label}
            </NavLink>
          ))}
        </nav>

        {/* Right: Subtle live status indicator + Try Live Analysis */}
        <div className="navbar-right">
          {health ? (
            <span className="api-dot-pill is-online" title={`Model loaded on ${health.device.toUpperCase()}`}>
              <span className="api-dot" />
              <span>Online</span>
            </span>
          ) : (
            <button
              type="button"
              className="api-dot-pill is-offline"
              onClick={onRetryHealth}
              title={healthError ?? "Backend unreachable — click to retry"}
            >
              <span className="api-dot" />
              <span>Offline</span>
            </button>
          )}

          <button
            type="button"
            className="btn-primary-nav desktop-only"
            onClick={handleGoAnalyze}
          >
            Try Live Analysis
          </button>

          <button
            type="button"
            className="hamburger-btn"
            aria-label={mobileOpen ? "Close menu" : "Open menu"}
            aria-expanded={mobileOpen}
            onClick={() => setMobileOpen((prev) => !prev)}
          >
            {mobileOpen ? (
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round">
                <path d="M18 6L6 18M6 6l12 12" />
              </svg>
            ) : (
              <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round">
                <path d="M4 7h16M4 12h16M4 17h16" />
              </svg>
            )}
          </button>
        </div>
      </div>

      {/* Smooth Mobile Drawer */}
      <div className={`mobile-drawer ${mobileOpen ? "is-open" : ""}`} aria-hidden={!mobileOpen}>
        <nav className="mobile-drawer-nav" aria-label="Mobile menu">
          {NAV_LINKS.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              onClick={() => setMobileOpen(false)}
              className={({ isActive }) => `mobile-drawer-link ${isActive ? "is-active" : ""}`}
            >
              {item.label}
            </NavLink>
          ))}
          <button
            type="button"
            className="btn-primary-nav"
            style={{ width: "100%", marginTop: "0.5rem" }}
            onClick={handleGoAnalyze}
          >
            Try Live Analysis
          </button>
        </nav>
      </div>
    </header>
  );
}
