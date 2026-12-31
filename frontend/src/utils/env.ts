const DEFAULT_PRODUCTION_API_URL = "https://mammosense-api.onrender.com";

const rawPrimaryBase = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.trim();
const rawAltBase = (import.meta.env.VITE_API_URL as string | undefined)?.trim();
const rawCandidate = rawPrimaryBase && rawPrimaryBase.length > 0 ? rawPrimaryBase : rawAltBase;

const rawTimeout = (import.meta.env.VITE_API_TIMEOUT_MS as string | undefined)?.trim();
const rawAppName = (import.meta.env.VITE_APP_NAME as string | undefined)?.trim();

const parsedTimeout = rawTimeout ? Number.parseInt(rawTimeout, 10) : 90000;
const isBrowserLocalhost =
  typeof window !== "undefined" &&
  (window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1");

const isLocalhostTarget = (url: string): boolean =>
  /^https?:\/\/(localhost|127\.0\.0\.1|0\.0\.0\.0)(:\d+)?(\/|$)/i.test(url);

const isCloudBrowser = typeof window !== "undefined" && !isBrowserLocalhost;
const sanitizedCandidate =
  rawCandidate && rawCandidate.length > 0 && !(isCloudBrowser && isLocalhostTarget(rawCandidate))
    ? rawCandidate
    : "";

const fallbackBase =
  import.meta.env.DEV || isBrowserLocalhost ? "http://127.0.0.1:8000" : DEFAULT_PRODUCTION_API_URL;
const resolvedBase = (sanitizedCandidate || fallbackBase).replace(/\/+$/, "");

export const ENV_CONFIG = {
  appName: rawAppName && rawAppName.length > 0 ? rawAppName : "MammoSense",
  apiBaseUrl: resolvedBase,
  apiTimeoutMs: Number.isFinite(parsedTimeout) && parsedTimeout >= 1000 ? parsedTimeout : 90000,
  isCloudMissingApiEnv: resolvedBase.length === 0,
} as const;
