import { useEffect, type ReactNode } from "react";
import { useLocation } from "react-router-dom";
import type { HealthResponse } from "../types";
import { Footer } from "./Footer";
import { Navbar } from "./Navbar";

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
  const { pathname, hash } = useLocation();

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
      <Navbar health={health} healthError={healthError} onRetryHealth={onRetryHealth} />
      <main className="saas-main">{children}</main>
      <Footer />
    </div>
  );
}
