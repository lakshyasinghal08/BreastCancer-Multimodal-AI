import { Link, useLocation } from "react-router-dom";

interface Crumb {
  label: string;
  to?: string;
}

function buildCrumbs(pathname: string, search: string): Crumb[] {
  if (pathname === "/") return [];
  if (pathname === "/workspace") return [{ label: "Home", to: "/" }, { label: "Dashboard" }];
  if (pathname === "/patients") {
    return [{ label: "Home", to: "/" }, { label: "Dashboard", to: "/workspace" }, { label: "Patients" }];
  }
  if (pathname === "/demo-patients") {
    return [{ label: "Home", to: "/" }, { label: "Demo Patient Library" }];
  }
  if (pathname === "/cases") {
    return [{ label: "Home", to: "/" }, { label: "Dashboard", to: "/workspace" }, { label: "Cases" }];
  }
  if (pathname === "/analyze") {
    const isSample = search.includes("mode=sample");
    return [
      { label: "Home", to: "/" },
      { label: isSample ? "Sample Demo Analysis" : "Upload & AI Analysis" },
    ];
  }
  if (pathname === "/results/demo") {
    return [
      { label: "Home", to: "/" },
      { label: "Sample Demo", to: "/analyze?mode=sample" },
      { label: "Demo Result" },
    ];
  }
  if (pathname.startsWith("/results/")) {
    return [
      { label: "Home", to: "/" },
      { label: "Reports", to: "/reports" },
      { label: "Diagnostic Result" },
    ];
  }
  if (pathname === "/explainability/demo") {
    return [
      { label: "Home", to: "/" },
      { label: "Demo Result", to: "/results/demo" },
      { label: "Explainability" },
    ];
  }
  if (pathname.startsWith("/explainability/")) {
    return [
      { label: "Home", to: "/" },
      { label: "Reports", to: "/reports" },
      { label: "Explainability" },
    ];
  }
  if (pathname === "/advanced-explainability/demo") {
    return [
      { label: "Home", to: "/" },
      { label: "Demo Explainability", to: "/explainability/demo" },
      { label: "Counterfactual & What-If Lab" },
    ];
  }
  if (pathname.startsWith("/advanced-explainability/")) {
    return [
      { label: "Home", to: "/" },
      { label: "Reports", to: "/reports" },
      { label: "Counterfactual & What-If Lab" },
    ];
  }
  if (pathname === "/reports") {
    return [{ label: "Home", to: "/" }, { label: "Dashboard", to: "/workspace" }, { label: "Reports" }];
  }
  if (pathname === "/research") return [{ label: "Home", to: "/" }, { label: "Verified Research" }];
  if (pathname === "/research-dashboard") {
    return [{ label: "Home", to: "/" }, { label: "Research Validation Dashboard" }];
  }
  if (pathname === "/dataset-explorer") {
    return [
      { label: "Home", to: "/" },
      { label: "Research Validation", to: "/research-dashboard" },
      { label: "Dataset Explorer" },
    ];
  }
  if (pathname === "/architecture") return [{ label: "Home", to: "/" }, { label: "Architecture" }];
  if (pathname === "/system-status") return [{ label: "Home", to: "/" }, { label: "System Status" }];
  if (pathname === "/mlops") return [{ label: "Home", to: "/" }, { label: "MLOps Model Registry" }];
  if (pathname === "/monitoring") return [{ label: "Home", to: "/" }, { label: "Dashboard", to: "/workspace" }, { label: "Monitoring" }];
  if (pathname === "/admin") return [{ label: "Home", to: "/" }, { label: "Admin Dashboard" }];
  if (pathname === "/organization") return [{ label: "Home", to: "/" }, { label: "Dashboard", to: "/workspace" }, { label: "Organizations" }];
  if (pathname === "/departments") return [{ label: "Home", to: "/" }, { label: "Organizations", to: "/organization" }, { label: "Departments" }];
  if (pathname === "/users") return [{ label: "Home", to: "/" }, { label: "Organizations", to: "/organization" }, { label: "Users & Invites" }];
  if (pathname === "/roles") return [{ label: "Home", to: "/" }, { label: "Organizations", to: "/organization" }, { label: "Roles & Permissions" }];
  if (pathname === "/audit") return [{ label: "Home", to: "/" }, { label: "Organizations", to: "/organization" }, { label: "Enterprise Audit Trail" }];
  if (pathname === "/logs") return [{ label: "Home", to: "/" }, { label: "Admin", to: "/admin" }, { label: "Audit Logs" }];
  if (pathname === "/profile") {
    return [{ label: "Home", to: "/" }, { label: "Dashboard", to: "/workspace" }, { label: "Operator Profile" }];
  }
  if (pathname === "/login") return [{ label: "Home", to: "/" }, { label: "Sign In" }];
  if (pathname === "/register") return [{ label: "Home", to: "/" }, { label: "Create Account" }];
  return [{ label: "Home", to: "/" }];
}

export function Breadcrumbs() {
  const { pathname, search } = useLocation();
  const crumbs = buildCrumbs(pathname, search);
  if (crumbs.length === 0) return null;

  return (
    <nav
      aria-label="Breadcrumb"
      style={{
        display: "flex",
        alignItems: "center",
        flexWrap: "wrap",
        gap: "0.4rem",
        fontSize: "0.78rem",
        color: "#64748b",
        marginBottom: "1rem",
      }}
    >
      {crumbs.map((c, idx) => (
        <span key={`${c.label}-${idx}`} style={{ display: "inline-flex", alignItems: "center", gap: "0.4rem" }}>
          {idx > 0 && <span aria-hidden="true">/</span>}
          {c.to ? (
            <Link to={c.to} style={{ color: "#475569", textDecoration: "none", fontWeight: 500 }}>
              {c.label}
            </Link>
          ) : (
            <span style={{ color: "#0f172a", fontWeight: 600 }}>{c.label}</span>
          )}
        </span>
      ))}
    </nav>
  );
}
