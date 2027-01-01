import { useCallback, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useToast } from "./useToast";
import { fetchDemoCase, runDemoCase } from "../services/api";
import { saveDemoSession } from "../utils/demoSession";

export const FLAGSHIP_RESEARCH_DEMO_ID = "demo_multimodality_rescue";

export function useResearchDemo() {
  const navigate = useNavigate();
  const { showToast } = useToast();
  const [launchingResearchDemo, setLaunchingResearchDemo] = useState(false);

  const launchResearchDemo = useCallback(
    async (demoCaseId: string = FLAGSHIP_RESEARCH_DEMO_ID, targetRoute: "result" | "explainability" = "result") => {
      if (launchingResearchDemo) return;
      setLaunchingResearchDemo(true);
      try {
        const [demoPayload, runRes] = await Promise.all([
          fetchDemoCase(demoCaseId),
          runDemoCase(demoCaseId),
        ]);
        const sessionObj = {
          demoCase: demoPayload,
          result: runRes.result,
          generatedAt: runRes.generated_at,
        };
        saveDemoSession(sessionObj);
        showToast(
          `Research Demo ready: ${runRes.demo_case.patient_tag} — ${runRes.result.predicted_class}.`,
          "success"
        );
        const dest =
          targetRoute === "explainability"
            ? `/explainability/demo?demoCase=${encodeURIComponent(demoPayload.demo_case_id)}`
            : `/results/demo?demoCase=${encodeURIComponent(demoPayload.demo_case_id)}`;
        navigate(dest, { state: { demoSession: sessionObj } });
      } catch (err) {
        showToast(
          err instanceof Error ? err.message : "Could not launch Research Demo; opening Sample Library instead.",
          "info"
        );
        navigate("/analyze?mode=sample");
      } finally {
        setLaunchingResearchDemo(false);
      }
    },
    [launchingResearchDemo, navigate, showToast]
  );

  return { launchingResearchDemo, launchResearchDemo };
}
