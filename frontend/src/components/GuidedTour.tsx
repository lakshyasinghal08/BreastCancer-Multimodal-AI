import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { FLAGSHIP_RESEARCH_DEMO_ID } from "../hooks/useResearchDemo";

const TOUR_STORAGE_KEY = "mammosense_guided_tour_v1_state";
const RESTART_TOUR_EVENT = "mammosense:restart-tour";

export function restartGuidedTour(): void {
  try {
    window.localStorage.setItem(TOUR_STORAGE_KEY, "active");
  } catch {
    // Ignore storage unavailability
  }
  window.dispatchEvent(new CustomEvent(RESTART_TOUR_EVENT));
}

interface TourStep {
  number: number;
  title: string;
  description: string;
  actionLabel: string;
  route: string;
}

const TOUR_STEPS: TourStep[] = [
  {
    number: 1,
    title: "Choose Sample Case",
    description:
      "Browse 10 curated synthetic patients (Patients A–J) representing screening, full TCGA staging, and realistic missing-modality challenges—no upload needed.",
    actionLabel: "Open Sample Data",
    route: "/analyze?mode=sample",
  },
  {
    number: 2,
    title: "Run Prediction",
    description:
      "Click 'Run Demo' to execute the live frozen PyTorch fusion engine with automatic negative-infinity gating for any unavailable exams.",
    actionLabel: "View Live Demo Result",
    route: `/results/demo?demoCase=${FLAGSHIP_RESEARCH_DEMO_ID}`,
  },
  {
    number: 3,
    title: "Review Explainability",
    description:
      "Inspect learned modality attention weights (0.00% on absent exams), Grad-CAM / Grad-CAM++ heatmaps, SHAP feature drivers, and clinician triage rationale.",
    actionLabel: "Inspect XAI View",
    route: `/explainability/demo?demoCase=${FLAGSHIP_RESEARCH_DEMO_ID}`,
  },
  {
    number: 4,
    title: "Download PDF Report",
    description:
      "Export a clean 2-page A4 evaluation PDF report clearly stamped 'Synthetic Demo Data - Not For Clinical Use' directly from Results or Demo Patients.",
    actionLabel: "Open Demo Patients",
    route: "/demo-patients",
  },
  {
    number: 5,
    title: "Explore Research Dashboard",
    description:
      "Audit patient-disjoint 5-fold CV benchmarks, DeLong statistical tests, ultrasound noise curves, calibration improvements, and CPU latency.",
    actionLabel: "Explore Research",
    route: "/research",
  },
];

export function GuidedTour() {
  const navigate = useNavigate();
  const [visible, setVisible] = useState<boolean>(() => {
    try {
      const saved = window.localStorage.getItem(TOUR_STORAGE_KEY);
      return saved === null || saved === "active";
    } catch {
      return false;
    }
  });
  const [stepIdx, setStepIdx] = useState(0);

  useEffect(() => {
    const onRestart = () => {
      setStepIdx(0);
      setVisible(true);
    };
    window.addEventListener(RESTART_TOUR_EVENT, onRestart);
    return () => window.removeEventListener(RESTART_TOUR_EVENT, onRestart);
  }, []);

  if (!visible) return null;

  const current = TOUR_STEPS[stepIdx];

  const handleDismiss = (mode: "skipped" | "never") => {
    try {
      window.localStorage.setItem(TOUR_STORAGE_KEY, mode);
    } catch {
      // Ignore storage unavailability
    }
    setVisible(false);
  };

  return (
    <aside
      className="tour-floating-card"
      role="region"
      aria-label="Welcome to MammoSense Guided Tour"
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.5rem", marginBottom: "0.45rem" }}>
        <span className="status-badge is-done">
          Welcome to MammoSense &bull; Step {current.number} of {TOUR_STEPS.length}
        </span>
        <button
          type="button"
          className="btn btn-xs"
          onClick={() => handleDismiss("skipped")}
          aria-label="Skip guided tour"
        >
          Skip Tour
        </button>
      </div>

      <h3 style={{ margin: "0.15rem 0 0.3rem 0", fontSize: "1.02rem", fontWeight: 800, color: "#0f172a" }}>
        {current.title}
      </h3>
      <p style={{ margin: "0 0 0.75rem 0", fontSize: "0.82rem", color: "#334155", lineHeight: 1.5 }}>
        {current.description}
      </p>

      {/* Progress dots */}
      <div style={{ display: "flex", gap: "0.3rem", marginBottom: "0.75rem" }} aria-hidden="true">
        {TOUR_STEPS.map((st, i) => (
          <div
            key={st.number}
            style={{
              flex: 1,
              height: "4px",
              borderRadius: "999px",
              background: i <= stepIdx ? "#0f172a" : "#e2e8f0",
              transition: "background-color 0.2s ease",
            }}
          />
        ))}
      </div>

      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.45rem" }}>
        <div style={{ display: "flex", gap: "0.35rem" }}>
          <button
            type="button"
            className="btn btn-xs"
            disabled={stepIdx === 0}
            onClick={() => setStepIdx((s) => Math.max(0, s - 1))}
          >
            ← Back
          </button>
          <button
            type="button"
            className="btn btn-xs"
            onClick={() => handleDismiss("never")}
          >
            Never Show Again
          </button>
        </div>

        <div style={{ display: "flex", gap: "0.35rem" }}>
          <button
            type="button"
            className="btn btn-xs"
            onClick={() => navigate(current.route)}
          >
            {current.actionLabel}
          </button>
          {stepIdx < TOUR_STEPS.length - 1 ? (
            <button
              type="button"
              className="btn btn-navy btn-xs"
              onClick={() => setStepIdx((s) => Math.min(TOUR_STEPS.length - 1, s + 1))}
            >
              Next →
            </button>
          ) : (
            <button
              type="button"
              className="btn btn-navy btn-xs"
              onClick={() => handleDismiss("skipped")}
            >
              Finish Tour ✓
            </button>
          )}
        </div>
      </div>
    </aside>
  );
}
