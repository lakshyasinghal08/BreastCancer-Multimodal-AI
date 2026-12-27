import { useCallback, useEffect, useState } from "react";
import { fetchHealth } from "../services/api";
import type { HealthResponse } from "../types";

export function useHealthStatus() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  const refreshHealth = useCallback(() => {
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
