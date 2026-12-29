import { useState } from "react";
import { Link, NavLink, useNavigate } from "react-router-dom";
import { useAuth } from "../hooks/useAuth";
import type { HealthResponse } from "../types";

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
  const { user, isAuthenticated, logout } = useAuth();
  const navigate = useNavigate();

  const navLinks: Array<{ to: string; label: string; end?: boolean }> = isAuthenticated
    ? [
        { to: "/workspace", label: "Dashboard" },
        { to: "/patients", label: "Patients" },
        { to: "/cases", label: "Cases" },
        { to: "/analyze", label: "Analysis" },
        { to: "/reports", label: "Reports" },
        { to: "/research", label: "Research" },
        { to: "/system-status", label: "System" },
      ]
    : [
        { to: "/", label: "Platform", end: true },
        { to: "/analyze?mode=sample", label: "Sample Demo" },
        { to: "/research", label: "Research" },
        { to: "/architecture", label: "Architecture" },
        { to: "/system-status", label: "Status" },
      ];

  const handleGoPrimary = () => {
    setMobileOpen(false);
    navigate(isAuthenticated ? "/analyze" : "/analyze?mode=sample");
  };

  const handleSignOut = async () => {
    setMobileOpen(false);
    await logout();
    navigate("/login");
  };

  return (
    <header className="saas-navbar">
      <div className="navbar-inner">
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

        <nav className="navbar-links" aria-label="Main navigation">
          {navLinks.map((item) => (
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

        <div className="navbar-right">
          {health ? (
            <Link
              to="/system-status"
              className="api-dot-pill is-online"
              title={`Model loaded on ${health.device.toUpperCase()} — Click for System Status`}
              style={{ textDecoration: "none" }}
            >
              <span className="api-dot" />
              <span>Online</span>
            </Link>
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

          {isAuthenticated && user ? (
            <div className="user-nav-menu desktop-only">
              <Link to="/profile" className="user-pill" title={`${user.email} (${user.role}) — View Profile`}>
                <span className="user-role-dot">{user.role}</span>
                <span>{user.name}</span>
              </Link>
              <button type="button" className="btn btn-xs" onClick={() => void handleSignOut()}>
                Logout
              </button>
            </div>
          ) : (
            <div className="user-nav-menu desktop-only">
              <Link to="/login" className="navbar-link">
                Sign In
              </Link>
              <button type="button" className="btn-primary-nav" onClick={handleGoPrimary}>
                Get Started
              </button>
            </div>
          )}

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

      <div className={`mobile-drawer ${mobileOpen ? "is-open" : ""}`} aria-hidden={!mobileOpen}>
        <nav className="mobile-drawer-nav" aria-label="Mobile menu">
          {navLinks.map((item) => (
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
          {isAuthenticated && user ? (
            <button
              type="button"
              className="btn"
              style={{ width: "100%", marginTop: "0.5rem" }}
              onClick={() => void handleSignOut()}
            >
              Sign Out ({user.name})
            </button>
          ) : (
            <button
              type="button"
              className="btn-primary-nav"
              style={{ width: "100%", marginTop: "0.5rem" }}
              onClick={handleGoPrimary}
            >
              Sign In / Get Started
            </button>
          )}
        </nav>
      </div>
    </header>
  );
}
