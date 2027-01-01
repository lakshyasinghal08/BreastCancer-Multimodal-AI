import { useEffect } from "react";
import { useLocation } from "react-router-dom";

const ROUTE_TITLES: Record<string, string> = {
  "/": "MammoSense — Missing-Modality Breast Cancer CDSS",
  "/workspace": "Dashboard — MammoSense",
  "/patients": "Patients — MammoSense",
  "/demo-patients": "Demo Patient Library — MammoSense",
  "/cases": "Clinical Cases — MammoSense",
  "/analyze": "AI Multimodal Analysis — MammoSense",
  "/results/demo": "Demo Evaluation Result — MammoSense",
  "/explainability/demo": "Demo Explainable AI — MammoSense",
  "/advanced-explainability/demo": "Counterfactual & What-If Lab — MammoSense",
  "/reports": "Diagnostic Reports — MammoSense",
  "/research": "Verified Research Benchmarks — MammoSense",
  "/research-dashboard": "Research Validation Dashboard — MammoSense",
  "/dataset-explorer": "Dataset Explorer — MammoSense",
  "/architecture": "System Architecture — MammoSense",
  "/system-status": "Production System Status — MammoSense",
  "/mlops": "MLOps Model Registry — MammoSense",
  "/monitoring": "Usage & Performance Monitoring — MammoSense",
  "/admin": "Admin Governance Dashboard — MammoSense",
  "/logs": "Structured Audit Logs — MammoSense",
  "/profile": "Operator Profile — MammoSense",
  "/login": "Sign In — MammoSense",
  "/register": "Register — MammoSense",
};

export function useDocumentTitle() {
  const { pathname } = useLocation();

  useEffect(() => {
    if (ROUTE_TITLES[pathname]) {
      document.title = ROUTE_TITLES[pathname];
      return;
    }
    if (pathname.startsWith("/results/")) {
      document.title = "Diagnostic Report Result — MammoSense";
    } else if (pathname.startsWith("/explainability/")) {
      document.title = "Explainable AI Reasoning — MammoSense";
    } else if (pathname.startsWith("/advanced-explainability/")) {
      document.title = "Counterfactual & What-If Simulation — MammoSense";
    } else {
      document.title = "MammoSense — Multimodal Breast Cancer AI";
    }
  }, [pathname]);
}
