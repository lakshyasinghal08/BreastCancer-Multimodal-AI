import { useCallback, useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { ClinicalSafetyBanner } from "../components/ClinicalSafetyBanner";
import { PageSkeleton, RetryableError } from "../components/ErrorBoundary";
import { DatasetExplorer } from "../components/research";
import { SaasCard } from "../components/ui";
import { fetchResearchDataset } from "../services/api";
import type { DatasetExplorerResponse } from "../types";

export function DatasetExplorerPage() {
  const [data, setData] = useState<DatasetExplorerResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setData(await fetchResearchDataset());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load dataset statistics.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  return (
    <div className="saas-section" style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
      <header
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "flex-end",
          flexWrap: "wrap",
          gap: "1rem",
        }}
      >
        <div>
          <span className="tech-pill" style={{ marginBottom: "0.45rem" }}>
            Phase 1 Verified Cohort Manifest (De-Identified Aggregates Only)
          </span>
          <h1 style={{ margin: 0, fontSize: "1.8rem", fontWeight: 800, letterSpacing: "-0.025em", color: "#0f172a" }}>
            Multimodal Dataset Explorer
          </h1>
          <p className="card-sub" style={{ marginTop: "0.35rem", marginBottom: 0 }}>
            Complete cohort audit across 2,685 namespaced patients and 7 breast cancer modalities with zero train/val/test patient leakage.
          </p>
        </div>
        <div style={{ display: "flex", gap: "0.55rem", flexWrap: "wrap" }}>
          <Link to="/research-dashboard" className="btn btn-navy btn-xs">
            Research Validation Dashboard &rarr;
          </Link>
          <Link to="/research" className="btn btn-xs">
            Raw Benchmarks
          </Link>
        </div>
      </header>

      <ClinicalSafetyBanner />

      {loading && <PageSkeleton cards={3} />}
      {error && !loading && <RetryableError message={error} onRetry={() => void load()} />}
      {!loading && !error && data && (
        <SaasCard>
          <DatasetExplorer data={data} />
        </SaasCard>
      )}
    </div>
  );
}
