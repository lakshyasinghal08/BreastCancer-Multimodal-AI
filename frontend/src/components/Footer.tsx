import { Link } from "react-router-dom";
import { restartGuidedTour } from "./GuidedTour";
import { useResearchDemo } from "../hooks/useResearchDemo";

export function Footer() {
  const { launchingResearchDemo, launchResearchDemo } = useResearchDemo();

  return (
    <footer className="saas-footer">
      <div className="footer-container">
        <div className="footer-grid">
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
              Missing-modality-resilient breast oncology decision support powered by calibrated multimodal fusion and multi-level XAI.
            </p>
            <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap", marginTop: "0.65rem" }}>
              <button
                type="button"
                className="btn btn-navy btn-xs"
                disabled={launchingResearchDemo}
                onClick={() => void launchResearchDemo()}
              >
                {launchingResearchDemo ? "Launching..." : "Research Demo →"}
              </button>
              <button
                type="button"
                className="btn btn-xs"
                onClick={() => restartGuidedTour()}
              >
                Restart Tour
              </button>
            </div>
          </div>

          <div>
            <h3 className="footer-col-title">Platform</h3>
            <div className="footer-link-list">
              <Link to="/">Overview</Link>
              <Link to="/analyze">Live Analysis</Link>
              <Link to="/analyze?mode=sample">Sample Data Demo</Link>
              <Link to="/demo-patients">Demo Patient Library</Link>
              <Link to="/advanced-explainability/demo">What-If &amp; Counterfactual Lab</Link>
              <Link to="/research-dashboard">Research Validation Dashboard</Link>
              <Link to="/dataset-explorer">Dataset Explorer</Link>
              <Link to="/research">Raw Benchmark Tables</Link>
              <Link to="/architecture">Model Architecture</Link>
              <Link to="/mlops">MLOps Registry</Link>
              <Link to="/system-status">System Status</Link>
            </div>
          </div>

          <div>
            <h3 className="footer-col-title">Clinical Workspace</h3>
            <div className="footer-link-list">
              <Link to="/workspace">Operations Dashboard</Link>
              <Link to="/patients">Patients Registry</Link>
              <Link to="/cases">Clinical Cases</Link>
              <Link to="/reports">Diagnostic Reports</Link>
              <Link to="/monitoring">Usage Monitoring</Link>
              <Link to="/admin">Admin Governance</Link>
              <Link to="/logs">Audit Logs</Link>
              <Link to="/profile">Operator Profile</Link>
            </div>
          </div>

          <div>
            <h3 className="footer-col-title">Governance &amp; Safety</h3>
            <p className="footer-copy" style={{ marginBottom: "0.6rem" }}>
              Built by <strong>Lakshya Singhal</strong> &middot;{" "}
              <a
                href="https://github.com/lakshyasinghal08/BreastCancer-Multimodal-AI"
                target="_blank"
                rel="noreferrer"
                className="footer-ext-link"
              >
                GitHub Repository
              </a>
            </p>
            <div className="footer-safety-card">
              Research decision-support prototype only. Not approved for standalone clinical diagnosis.
            </div>
          </div>
        </div>

        <div className="footer-bottom-bar">
          <span>&copy; 2026 MammoSense CDSS</span>
          <span>Verified PyTorch Checkpoints &bull; Zero-Leakage Splits &bull; CPU-Ready</span>
        </div>
      </div>
    </footer>
  );
}
