import { useEffect, type ReactNode } from "react";
import { useLocation } from "react-router-dom";
import { Breadcrumbs } from "../components/Breadcrumbs";
import { Footer } from "../components/Footer";
import { GuidedTour } from "../components/GuidedTour";
import { Navbar } from "../components/Navbar";
import { useDocumentTitle } from "../hooks/useDocumentTitle";
import type { HealthResponse } from "../types";

export function MainLayout({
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
  const { pathname, hash } = useLocation();
  useDocumentTitle();

  useEffect(() => {
    if (hash) {
      const target = document.getElementById(hash.slice(1));
      if (target) {
        target.scrollIntoView({ behavior: "smooth", block: "start" });
        return;
      }
    }
    window.scrollTo({ top: 0, behavior: "auto" });
  }, [pathname, hash]);

  return (
    <div className="app-shell">
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>
      <Navbar health={health} healthError={healthError} onRetryHealth={onRetryHealth} />
      <main id="main-content" tabIndex={-1} className="saas-main page-fade-enter" key={pathname}>
        <Breadcrumbs />
        {children}
      </main>
      <GuidedTour />
      <Footer />
    </div>
  );
}
