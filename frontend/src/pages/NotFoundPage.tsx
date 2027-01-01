import { Link } from "react-router-dom";

export function NotFoundPage() {
  return (
    <div
      className="saas-card"
      style={{
        maxWidth: 640,
        margin: "3.2rem auto",
        padding: "2.4rem 2rem",
        textAlign: "center",
      }}
    >
      <span className="tech-pill" style={{ marginBottom: "0.65rem" }}>
        HTTP 404 — Route Not Found
      </span>
      <h1 style={{ margin: "0 0 0.5rem", fontSize: "1.75rem", fontWeight: 800, color: "#0f172a" }}>
        This MammoSense page does not exist
      </h1>
      <p className="card-sub" style={{ maxWidth: 460, margin: "0 auto 1.4rem" }}>
        The requested route could not be matched. Return to the main clinical platform, try the sample AI demo, or open the Research Validation Dashboard.
      </p>
      <div style={{ display: "flex", gap: "0.65rem", justifyContent: "center", flexWrap: "wrap" }}>
        <Link to="/" className="btn btn-navy">Return Home</Link>
        <Link to="/analyze?mode=sample" className="btn">Sample AI Demo</Link>
        <Link to="/research-dashboard" className="btn">Research Dashboard</Link>
        <Link to="/system-status" className="btn">System Status</Link>
      </div>
    </div>
  );
}
