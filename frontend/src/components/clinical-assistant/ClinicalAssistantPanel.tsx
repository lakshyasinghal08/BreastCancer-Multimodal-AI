import { useCallback, useEffect, useState } from "react";
import {
  askAssistantAboutCase,
  askDemoAssistantAboutCase,
  fetchAssistantReport,
  fetchDemoAssistantReport,
} from "../../services/api";
import type { ClinicalAssistantReportResponse } from "../../types";
import { PageSkeleton, RetryableError } from "../ErrorBoundary";
import { ChatInterface } from "./ChatInterface";
import { ConfidenceCard } from "./ConfidenceCard";
import { EvidenceCard } from "./EvidenceCard";
import { ReasoningCard } from "./ReasoningCard";

interface ClinicalAssistantPanelProps {
  reportId?: string;
  demoCaseId?: string;
}

export function ClinicalAssistantPanel({
  reportId,
  demoCaseId,
}: ClinicalAssistantPanelProps) {
  const [expanded, setExpanded] = useState(true);
  const [data, setData] = useState<ClinicalAssistantReportResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadAssistant = useCallback(async () => {
    if (!demoCaseId && !reportId) {
      setLoading(false);
      return;
    }
    setLoading(true);
    setErrorMsg(null);
    try {
      const resp = demoCaseId
        ? await fetchDemoAssistantReport(demoCaseId)
        : await fetchAssistantReport(reportId!);
      setData(resp);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load AI Clinical Assistant.");
    } finally {
      setLoading(false);
    }
  }, [demoCaseId, reportId]);

  useEffect(() => {
    void loadAssistant();
  }, [loadAssistant]);

  if (!demoCaseId && !reportId) {
    return null;
  }

  return (
    <section className="saas-card" style={{ marginBottom: "1.25rem", background: "#fcfdff" }} aria-label="AI Clinical Assistant">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.75rem" }}>
        <div>
          <span className="status-badge is-done" style={{ marginBottom: "0.3rem" }}>
            Phase 7 &bull; Intelligent Clinical Reasoning Layer
          </span>
          <h2 className="card-h" style={{ margin: 0, fontSize: "1.2rem" }}>
            AI Clinical Assistant — Why This Prediction &amp; Reliability Review
          </h2>
        </div>
        <button
          type="button"
          className="btn btn-xs"
          aria-expanded={expanded}
          onClick={() => setExpanded((prev) => !prev)}
        >
          {expanded ? "Collapse Assistant" : "Expand Assistant"}
        </button>
      </div>

      {expanded && (
        <div style={{ marginTop: "1rem", display: "grid", gap: "1rem" }}>
          {loading ? (
            <PageSkeleton cards={2} />
          ) : errorMsg ? (
            <RetryableError message={errorMsg} onRetry={() => void loadAssistant()} />
          ) : !data ? (
            <div className="empty-state-box">No clinical reasoning summary available for this session.</div>
          ) : (
            <>
              <ReasoningCard
                predictionSummary={data.prediction_summary}
                reasoning={data.clinical_reasoning}
                narrative={data.assistant_narrative}
                reviewPoints={data.review_points}
              />

              <EvidenceCard
                evidence={data.evidence}
                missingInfo={data.missing_information}
              />

              <ConfidenceCard analysis={data.confidence_analysis} />

              <ChatInterface
                reportId={data.report_id}
                onAskQuestion={(q) =>
                  demoCaseId
                    ? askDemoAssistantAboutCase(demoCaseId, q)
                    : askAssistantAboutCase(reportId!, q)
                }
              />

              <div
                role="note"
                style={{
                  padding: "0.65rem 0.9rem",
                  background: "#fffbeb",
                  border: "1px solid #fde68a",
                  borderRadius: "10px",
                  fontSize: "0.78rem",
                  color: "#92400e",
                  fontWeight: 600,
                }}
              >
                Medical Safety Notice: {data.safety_notice}
              </div>
            </>
          )}
        </div>
      )}
    </section>
  );
}
