import { Link } from "react-router-dom";

export function Footer() {
  return (
    <footer className="saas-footer">
      <div className="footer-container">
        <div className="footer-grid">
          {/* Column 1 — Brand */}
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: "0.6rem", marginBottom: "0.7rem" }}>
              <span className="brand-shield" style={{ width: 28, height: 28, borderRadius: 7 }} aria-hidden="true">
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#ffffff" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
                  <rect x="3" y="3" width="18" height="18" rx="5" />
                  <path d="M7 12h2.5l2-4.5 2.5 9 2-4.5H17" />
                </svg>
              </span>
              <span style={{ fontWeight: 700, fontSize: "0.98rem", color: "#0f172a" }}>MammoSense</span>
            </div>
            <p className="footer-copy">
              Missing-modality-resilient breast cancer decision support backed by verified clinical benchmarks.
            </p>
          </div>

          {/* Column 2 — Platform */}
          <div>
            <h3 className="footer-col-title">Platform</h3>
            <div className="footer-link-list">
              <Link to="/">Overview</Link>
              <Link to="/analyze?mode=sample">Sample Data Demo</Link>
              <Link to="/workspace">Dashboard</Link>
              <Link to="/patients">Patients</Link>
              <Link to="/cases">Cases</Link>
              <Link to="/reports">Reports</Link>
              <Link to="/system-status">System Status</Link>
            </div>
          </div>

          {/* Column 3 — Technical Integrity */}
          <div>
            <h3 className="footer-col-title">Technical Integrity</h3>
            <div className="footer-link-list">
              <Link to="/architecture#missing-modality">Missing-Modality Fusion</Link>
              <Link to="/research#xai">Explainable AI (XAI)</Link>
              <Link to="/research#calibration">Calibration &amp; Safety</Link>
              <Link to="/architecture#reproducibility">Zero-Leakage Splits</Link>
            </div>
          </div>

          {/* Column 4 — Project & Safety */}
          <div>
            <h3 className="footer-col-title">Project &amp; Safety</h3>
            <p className="footer-copy" style={{ marginBottom: "0.6rem" }}>
              Built by <strong>Lakshya Singhal</strong> (B.Tech AI &amp; Data Science) &middot;{" "}
              <a
                href="https://github.com/lakshyasinghal08"
                target="_blank"
                rel="noreferrer"
                className="footer-ext-link"
              >
                GitHub
              </a>
            </p>
            <div className="footer-safety-card">
              Research decision-support prototype only. Not approved for standalone clinical diagnosis.
            </div>
          </div>
        </div>

        <div className="footer-bottom-bar">
          <span>&copy; 2026 MammoSense</span>
          <span>Verified Local Checkpoints &bull; CPU-Ready</span>
        </div>
      </div>
    </footer>
  );
}
