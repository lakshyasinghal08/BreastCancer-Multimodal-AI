import type {
  BenchmarksResponse,
  HealthResponse,
  ModelsResponse,
  PredictResponse,
  PresetCaseResponse,
  TaskType,
} from "./types";

const API_BASE =
  (import.meta.env.VITE_API_BASE_URL as string | undefined) || "http://127.0.0.1:8000";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(`${API_BASE}${path}`, init);
  if (!resp.ok) {
    let msg = `HTTP ${resp.status}`;
    try {
      const errBody = (await resp.json()) as { detail?: string };
      if (errBody.detail) msg = errBody.detail;
    } catch {
      const txt = await resp.text();
      if (txt) msg = txt;
    }
    throw new Error(msg);
  }
  return (await resp.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health");
}

export function fetchModels(): Promise<ModelsResponse> {
  return requestJson<ModelsResponse>("/models");
}

export function fetchBenchmarks(): Promise<BenchmarksResponse> {
  return requestJson<BenchmarksResponse>("/benchmarks");
}

export function fetchPreset(presetId: string): Promise<PresetCaseResponse> {
  return requestJson<PresetCaseResponse>(`/presets/${encodeURIComponent(presetId)}`);
}

export interface PredictFormPayload {
  taskType: TaskType;
  imageFiles: Partial<Record<"mammography" | "ultrasound" | "histopathology" | "mri", File | null>>;
  clinicalText?: string;
  ehrText?: string;
  rnaCnvText?: string;
}

export function runPrediction(payload: PredictFormPayload): Promise<PredictResponse> {
  const form = new FormData();
  form.append("task_type", payload.taskType);

  const fileKeys: Array<"mammography" | "ultrasound" | "histopathology" | "mri"> = [
    "mammography",
    "ultrasound",
    "histopathology",
    "mri",
  ];
  for (const key of fileKeys) {
    const file = payload.imageFiles[key];
    if (file) {
      form.append(`${key}_file`, file, file.name);
    }
  }
  if (payload.clinicalText?.trim()) {
    form.append("clinical_data", payload.clinicalText.trim());
  }
  if (payload.ehrText?.trim()) {
    form.append("ehr_data", payload.ehrText.trim());
  }
  if (payload.rnaCnvText?.trim()) {
    form.append("rna_cnv_data", payload.rnaCnvText.trim());
  }

  return requestJson<PredictResponse>("/predict", {
    method: "POST",
    body: form,
  });
}

export function base64ToFile(base64Data: string, filename: string, contentType: string): File {
  const binStr = atob(base64Data);
  const bytes = new Uint8Array(binStr.length);
  for (let i = 0; i < binStr.length; i += 1) {
    bytes[i] = binStr.charCodeAt(i);
  }
  return new File([bytes], filename, { type: contentType });
}
