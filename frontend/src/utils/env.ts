const rawBase = (import.meta.env.VITE_API_BASE_URL as string | undefined)?.trim();
const rawTimeout = (import.meta.env.VITE_API_TIMEOUT_MS as string | undefined)?.trim();
const rawAppName = (import.meta.env.VITE_APP_NAME as string | undefined)?.trim();

const parsedTimeout = rawTimeout ? Number.parseInt(rawTimeout, 10) : 60000;

export const ENV_CONFIG = {
  appName: rawAppName && rawAppName.length > 0 ? rawAppName : "MammoSense",
  apiBaseUrl: (rawBase && rawBase.length > 0 ? rawBase : "http://127.0.0.1:8000").replace(/\/+$/, ""),
  apiTimeoutMs: Number.isFinite(parsedTimeout) && parsedTimeout >= 1000 ? parsedTimeout : 60000,
} as const;
