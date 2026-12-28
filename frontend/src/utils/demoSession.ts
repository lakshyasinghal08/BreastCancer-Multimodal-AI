import type { DemoSessionState } from "../types";

const DEMO_SESSION_KEY = "mammosense_demo_evaluation_session";

export function saveDemoSession(payload: DemoSessionState): void {
  try {
    // Strip heavy Grad-CAM base64 strings if storage quota is tight, retrying cleanly
    window.sessionStorage.setItem(DEMO_SESSION_KEY, JSON.stringify(payload));
  } catch {
    try {
      const compact: DemoSessionState = {
        ...payload,
        demoCase: { ...payload.demoCase, images: [] },
        result: { ...payload.result, gradcam_overlays: [] },
      };
      window.sessionStorage.setItem(DEMO_SESSION_KEY, JSON.stringify(compact));
    } catch {
      // Ignore storage unavailability
    }
  }
}

export function loadDemoSession(): DemoSessionState | null {
  try {
    const raw = window.sessionStorage.getItem(DEMO_SESSION_KEY);
    if (!raw) return null;
    return JSON.parse(raw) as DemoSessionState;
  } catch {
    return null;
  }
}

export function clearDemoSession(): void {
  try {
    window.sessionStorage.removeItem(DEMO_SESSION_KEY);
  } catch {
    // Ignore storage unavailability
  }
}
