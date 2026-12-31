import { lazy, type ComponentType, type LazyExoticComponent } from "react";

const CHUNK_RELOAD_STORAGE_KEY = "mammosense_chunk_reload_at";
const CHUNK_RELOAD_COOLDOWN_MS = 15_000;

export function isChunkLoadError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err ?? "");
  return (
    /Failed to fetch dynamically imported module/i.test(msg) ||
    /Importing a module script failed/i.test(msg) ||
    /error loading dynamically imported module/i.test(msg) ||
    /Unable to preload CSS/i.test(msg) ||
    /ChunkLoadError/i.test(msg)
  );
}

export function clearChunkReloadGuard(): void {
  try {
    window.sessionStorage.removeItem(CHUNK_RELOAD_STORAGE_KEY);
  } catch {
    // Ignore storage unavailability
  }
}

export function tryRecoverChunkLoad(): boolean {
  if (typeof window === "undefined") {
    return false;
  }
  try {
    const now = Date.now();
    const rawLast = window.sessionStorage.getItem(CHUNK_RELOAD_STORAGE_KEY);
    const lastReloadAt = rawLast ? Number.parseInt(rawLast, 10) : 0;
    if (!Number.isFinite(lastReloadAt) || now - lastReloadAt > CHUNK_RELOAD_COOLDOWN_MS) {
      window.sessionStorage.setItem(CHUNK_RELOAD_STORAGE_KEY, String(now));
      window.location.reload();
      return true;
    }
  } catch {
    return false;
  }
  return false;
}

export function installVitePreloadErrorHandler(): void {
  if (typeof window === "undefined") {
    return;
  }
  window.addEventListener("vite:preloadError", (event) => {
    event.preventDefault();
    if (!tryRecoverChunkLoad()) {
      console.error("Vite module preload failed repeatedly:", event.payload);
    }
  });
}

// eslint-disable-next-line @typescript-eslint/no-explicit-any
export function lazyWithRetry<T extends ComponentType<any>>(
  factory: () => Promise<{ default: T }>,
  maxRetries = 2
): LazyExoticComponent<T> {
  return lazy(async () => {
    let lastError: unknown;
    for (let attempt = 0; attempt <= maxRetries; attempt += 1) {
      try {
        const mod = await factory();
        return mod;
      } catch (err) {
        lastError = err;
        if (attempt < maxRetries) {
          await new Promise((resolve) => window.setTimeout(resolve, (attempt + 1) * 400));
        }
      }
    }

    if (isChunkLoadError(lastError) && tryRecoverChunkLoad()) {
      // Hold React Suspense briefly while the browser navigates to the fresh index.html
      return new Promise<{ default: T }>(() => {});
    }
    throw lastError;
  });
}
