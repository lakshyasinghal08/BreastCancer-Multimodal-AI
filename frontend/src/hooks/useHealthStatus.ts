import { useCallback, useEffect, useState } from "react";
import { fetchHealth } from "../services/api";
import type { HealthResponse } from "../types";
import { ENV_CONFIG } from "../utils/env";

export function useHealthStatus() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const refreshHealth = useCallback(() => {
    if (ENV_CONFIG.isCloudMissingApiEnv) {
      setHealth(null);
      setHealthError(
        "VITE_API_BASE_URL is not configured for this deployed frontend — set it in Vercel Project Settings to your Render backend URL."
      );
      return;
    }
    fetchHealth()
      .then((res) => {
        setHealth(res);
        setHealthError(null);
      })
      .catch((err) => {
        setHealth(null);
        setHealthError(err instanceof Error ? err.message : "Backend offline");
      });
  }, []);

  useEffect(() => {
    refreshHealth();
  }, [refreshHealth]);

  return { health, healthError, refreshHealth };
}
