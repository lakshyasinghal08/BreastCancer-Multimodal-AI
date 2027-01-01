import type {
  AdminOverviewResponse,
  ApiErrorDetail,
  ApiVersionInfo,
  AssistantChatMessage,
  AssistantChatResponse,
  AuditLogsResponse,
  AuthTokenResponse,
  AuthUser,
  BenchmarksResponse,
  CaseCommentItem,
  CaseDetailResponse,
  CaseSummaryResponse,
  CaseTimelineEventItem,
  ClinicalAssistantReportResponse,
  ClinicalNoteItem,
  CounterfactualResponse,
  CreateCasePayload,
  CreatePatientPayload,
  DatasetExplorerResponse,
  DemoCasePayloadResponse,
  DemoCasesListResponse,
  DemoExplainabilityResponse,
  DemoReportResponse,
  DemoRunResponse,
  DepartmentSummary,
  DiagnosticReportDetail,
  DiagnosticReportSummary,
  EnterpriseAuditLogItem,
  EnterpriseWorkspaceResponse,
  ExplainabilitySummaryResponse,
  HealthResponse,
  LoginPayload,
  MissingModalityResponse,
  MLOpsRegistryResponse,
  MLOpsSwitchPreviewResponse,
  ModalityImpactResponse,
  ModelsResponse,
  MonitoringMetricsResponse,
  NotificationItem,
  OrganizationSummary,
  OrganizationUserItem,
  PatientDetailResponse,
  PatientSummaryResponse,
  PermissionMatrixResponse,
  PredictResponse,
  PresetCaseResponse,
  RegisterPayload,
  ResearchAblationResponse,
  ResearchComparisonResponse,
  ResearchMetricsResponse,
  SimulationRequest,
  SimulationResponse,
  SystemStatusResponse,
  TaskType,
  UpdateCasePayload,
  WorkspaceSummaryResponse,
} from "../types";
import { ENV_CONFIG } from "../utils/env";
export { base64ToFile } from "../utils/formatters";

export const AUTH_TOKEN_KEY = "mammosense_access_token";

export function getStoredToken(): string | null {
  try {
    return window.localStorage.getItem(AUTH_TOKEN_KEY);
  } catch {
    return null;
  }
}

export function setStoredToken(token: string | null): void {
  try {
    if (token) {
      window.localStorage.setItem(AUTH_TOKEN_KEY, token);
    } else {
      window.localStorage.removeItem(AUTH_TOKEN_KEY);
    }
  } catch {
    // Ignore storage unavailability
  }
}

export class MammoSenseApiError extends Error {
  readonly statusCode: number;
  readonly errorCode: string;
  readonly requestId: string | null;

  constructor(message: string, statusCode: number, errorCode = "API_ERROR", requestId: string | null = null) {
    super(message);
    this.name = "MammoSenseApiError";
    this.statusCode = statusCode;
    this.errorCode = errorCode;
    this.requestId = requestId;
  }
}

async function performFetchWithRetry(path: string, init?: RequestInit): Promise<Response> {
  const method = (init?.method ?? "GET").toUpperCase();
  const isReadMethod = method === "GET" || method === "HEAD";
  const isTransientSafePost = method === "POST" && (path === "/predict" || path === "/demo/report/pdf");
  const canRetryTransient = (isReadMethod || isTransientSafePost) && !init?.signal;
  const maxAttempts = isReadMethod && canRetryTransient ? 3 : canRetryTransient ? 2 : 1;

  for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
    const controller = new AbortController();
    const timeoutHandle = window.setTimeout(() => controller.abort(), ENV_CONFIG.apiTimeoutMs);

    const headers = new Headers(init?.headers ?? {});
    const token = getStoredToken();
    if (token && !headers.has("Authorization")) {
      headers.set("Authorization", `Bearer ${token}`);
    }

    try {
      const resp = await fetch(`${ENV_CONFIG.apiBaseUrl}${path}`, {
        ...init,
        headers,
        signal: init?.signal ?? controller.signal,
      });

      if (!resp.ok) {
        if ((resp.status === 502 || resp.status === 503 || resp.status === 504) && attempt < maxAttempts) {
          window.clearTimeout(timeoutHandle);
          await new Promise((resolve) => window.setTimeout(resolve, attempt * 2500));
          continue;
        }
        let msg =
          resp.status === 502 || resp.status === 503 || resp.status === 504
            ? `Backend temporarily unavailable (HTTP ${resp.status}). If running on Render free tier, wait a few seconds and retry.`
            : `HTTP ${resp.status}`;
        let errorCode = "HTTP_ERROR";
        let requestId: string | null = resp.headers.get("X-Request-ID");
        try {
          const errBody = (await resp.json()) as Partial<ApiErrorDetail>;
          if (errBody.detail) {
            msg = typeof errBody.detail === "string" ? errBody.detail : JSON.stringify(errBody.detail);
          }
          if (errBody.error_code) errorCode = errBody.error_code;
          if (errBody.request_id) requestId = errBody.request_id;
        } catch {
          const txt = await resp.text();
          if (txt && !txt.trimStart().startsWith("<")) {
            msg = txt;
          }
        }
        throw new MammoSenseApiError(msg, resp.status, errorCode, requestId);
      }

      return resp;
    } catch (err) {
      if (err instanceof MammoSenseApiError) {
        throw err;
      }
      if (err instanceof DOMException && err.name === "AbortError") {
        throw new MammoSenseApiError("Request timed out waiting for MammoSense API.", 408, "TIMEOUT");
      }
      if (attempt < maxAttempts) {
        await new Promise((resolve) => window.setTimeout(resolve, attempt * 2500));
        continue;
      }
      const rawMsg = err instanceof Error ? err.message : "Network connection failed";
      throw new MammoSenseApiError(
        `${rawMsg}. Check backend connectivity at ${ENV_CONFIG.apiBaseUrl || "API server"} (Render free instances may need 15–30s on cold wake-up).`,
        0,
        "NETWORK_ERROR"
      );
    } finally {
      window.clearTimeout(timeoutHandle);
    }
  }
  throw new MammoSenseApiError("Unable to reach MammoSense API.", 0, "NETWORK_ERROR");
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const resp = await performFetchWithRetry(path, init);
  return (await resp.json()) as T;
}

function toQueryString(params: Record<string, string | undefined | null>): string {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v.trim() !== "") {
      sp.set(k, v.trim());
    }
  }
  const qs = sp.toString();
  return qs ? `?${qs}` : "";
}

let _cachedModelsPromise: Promise<ModelsResponse> | null = null;
let _cachedBenchmarksPromise: Promise<BenchmarksResponse> | null = null;

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/health");
}

export function fetchModels(): Promise<ModelsResponse> {
  if (!_cachedModelsPromise) {
    _cachedModelsPromise = requestJson<ModelsResponse>("/models").catch((err) => {
      _cachedModelsPromise = null;
      throw err;
    });
  }
  return _cachedModelsPromise;
}

export function fetchBenchmarks(): Promise<BenchmarksResponse> {
  if (!_cachedBenchmarksPromise) {
    _cachedBenchmarksPromise = requestJson<BenchmarksResponse>("/benchmarks").catch((err) => {
      _cachedBenchmarksPromise = null;
      throw err;
    });
  }
  return _cachedBenchmarksPromise;
}

export function fetchWorkspaceSummary(): Promise<WorkspaceSummaryResponse> {
  return requestJson<WorkspaceSummaryResponse>("/workspace/summary");
}

export function fetchPreset(presetId: string): Promise<PresetCaseResponse> {
  return requestJson<PresetCaseResponse>(`/presets/${encodeURIComponent(presetId)}`);
}

// ---------------- Auth Endpoints ----------------
export function registerUser(payload: RegisterPayload): Promise<AuthTokenResponse> {
  return requestJson<AuthTokenResponse>("/auth/register", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function loginUser(payload: LoginPayload): Promise<AuthTokenResponse> {
  return requestJson<AuthTokenResponse>("/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function logoutUser(): Promise<{ status: string; detail: string }> {
  return requestJson<{ status: string; detail: string }>("/auth/logout", {
    method: "POST",
  });
}

export function fetchCurrentUser(): Promise<AuthUser> {
  return requestJson<AuthUser>("/auth/me");
}

// ---------------- Patient Management Endpoints ----------------
export function createPatient(payload: CreatePatientPayload): Promise<PatientSummaryResponse> {
  return requestJson<PatientSummaryResponse>("/patients", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function listPatients(search?: string): Promise<PatientSummaryResponse[]> {
  return requestJson<PatientSummaryResponse[]>(`/patients${toQueryString({ search })}`);
}

export function getPatientDetails(patientId: string): Promise<PatientDetailResponse> {
  return requestJson<PatientDetailResponse>(`/patients/${encodeURIComponent(patientId)}`);
}

export function deletePatient(patientId: string): Promise<{ deleted: boolean; patient_id: string }> {
  return requestJson<{ deleted: boolean; patient_id: string }>(`/patients/${encodeURIComponent(patientId)}`, {
    method: "DELETE",
  });
}

// ---------------- Case & Report Endpoints ----------------
export function createCase(payload: CreateCasePayload): Promise<CaseDetailResponse> {
  return requestJson<CaseDetailResponse>("/cases", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function listCases(filters?: {
  search?: string;
  status?: string;
  task_type?: string;
  patient_id?: string;
}): Promise<CaseSummaryResponse[]> {
  const qs = filters ? toQueryString(filters) : "";
  return requestJson<CaseSummaryResponse[]>(`/cases${qs}`);
}

export function getCaseDetails(caseId: string): Promise<CaseDetailResponse> {
  return requestJson<CaseDetailResponse>(`/cases/${encodeURIComponent(caseId)}`);
}

export function updateCase(caseId: string, payload: UpdateCasePayload): Promise<CaseDetailResponse> {
  return requestJson<CaseDetailResponse>(`/cases/${encodeURIComponent(caseId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function deleteCase(caseId: string): Promise<{ deleted: boolean; case_id: string }> {
  return requestJson<{ deleted: boolean; case_id: string }>(`/cases/${encodeURIComponent(caseId)}`, {
    method: "DELETE",
  });
}

export function listReports(filters?: {
  search?: string;
  task_type?: string;
  triage_tier?: string;
}): Promise<DiagnosticReportSummary[]> {
  const qs = filters ? toQueryString(filters) : "";
  return requestJson<DiagnosticReportSummary[]>(`/reports${qs}`);
}

export function getReportDetail(reportId: string): Promise<DiagnosticReportDetail> {
  return requestJson<DiagnosticReportDetail>(`/reports/${encodeURIComponent(reportId)}`);
}

export function getExplainabilitySummary(reportId: string): Promise<ExplainabilitySummaryResponse> {
  return requestJson<ExplainabilitySummaryResponse>(`/explainability/${encodeURIComponent(reportId)}`);
}

export async function downloadReportPdf(reportId: string): Promise<void> {
  const resp = await performFetchWithRetry(`/reports/${encodeURIComponent(reportId)}/pdf`, {
    method: "GET",
  });
  const blob = await resp.blob();
  const url = window.URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `MammoSense_Report_${reportId.slice(0, 10)}.pdf`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.URL.revokeObjectURL(url);
}

let _cachedDemoCasesPromise: Promise<DemoCasesListResponse> | null = null;
const _cachedDemoCasePayloads = new Map<string, Promise<DemoCasePayloadResponse>>();

// ---------------- Public Demo Showcase Endpoints ----------------
export function fetchDemoCases(filters?: {
  search?: string;
  task_type?: string;
  difficulty?: string;
}): Promise<DemoCasesListResponse> {
  const qs = filters ? toQueryString(filters) : "";
  if (!qs) {
    if (!_cachedDemoCasesPromise) {
      _cachedDemoCasesPromise = requestJson<DemoCasesListResponse>("/demo/cases").catch((err) => {
        _cachedDemoCasesPromise = null;
        throw err;
      });
    }
    return _cachedDemoCasesPromise;
  }
  return requestJson<DemoCasesListResponse>(`/demo/cases${qs}`);
}

export function fetchSystemStatus(): Promise<SystemStatusResponse> {
  return requestJson<SystemStatusResponse>("/system/status");
}

export function fetchDemoCase(demoCaseId: string): Promise<DemoCasePayloadResponse> {
  const key = demoCaseId.trim().toLowerCase();
  const cached = _cachedDemoCasePayloads.get(key);
  if (cached) return cached;
  const req = requestJson<DemoCasePayloadResponse>(`/demo/cases/${encodeURIComponent(demoCaseId)}`).catch((err) => {
    _cachedDemoCasePayloads.delete(key);
    throw err;
  });
  _cachedDemoCasePayloads.set(key, req);
  return req;
}

export function runDemoCase(demoCaseId: string): Promise<DemoRunResponse> {
  return requestJson<DemoRunResponse>(`/demo/run/${encodeURIComponent(demoCaseId)}`, {
    method: "POST",
  });
}

export function fetchDemoReport(demoCaseId: string): Promise<DemoReportResponse> {
  return requestJson<DemoReportResponse>(`/demo/report/${encodeURIComponent(demoCaseId)}`);
}

export function fetchDemoExplainability(demoCaseId: string): Promise<DemoExplainabilityResponse> {
  return requestJson<DemoExplainabilityResponse>(`/demo/explainability/${encodeURIComponent(demoCaseId)}`);
}

export async function downloadDemoReportPdfById(demoCaseId: string, patientLabel?: string): Promise<void> {
  const resp = await performFetchWithRetry(`/demo/report/${encodeURIComponent(demoCaseId)}/pdf`, {
    method: "GET",
  });
  const blob = await resp.blob();
  const url = window.URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `MammoSense_Demo_Report_${patientLabel ?? demoCaseId}.pdf`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.URL.revokeObjectURL(url);
}

export async function downloadDemoReportPdf(params: {
  demoCaseId: string;
  demoPatientId: string;
  demoCaseTitle: string;
  taskType: TaskType | string;
  result: PredictResponse;
}): Promise<void> {
  const sanitizedResult: PredictResponse = {
    ...params.result,
    gradcam_overlays: params.result.gradcam_overlays.map((g) => ({
      ...g,
      gradcam_overlay_base64: "",
      gradcam_pp_overlay_base64: "",
      original_image_base64: "",
    })),
  };

  const resp = await performFetchWithRetry("/demo/report/pdf", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      demo_case_id: params.demoCaseId,
      demo_patient_id: params.demoPatientId,
      demo_case_title: params.demoCaseTitle,
      task_type: params.taskType,
      result: sanitizedResult,
    }),
  });
  const blob = await resp.blob();
  const url = window.URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `MammoSense_Demo_Report_${params.demoPatientId}.pdf`;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.URL.revokeObjectURL(url);
}

// ---------------- Live Inference Endpoint ----------------
export interface PredictFormPayload {
  taskType: TaskType;
  caseId?: string;
  patientIdentifier?: string;
  demoMode?: boolean;
  imageFiles: Partial<Record<"mammography" | "ultrasound" | "histopathology" | "mri", File | null>>;
  clinicalText?: string;
  ehrText?: string;
  rnaCnvText?: string;
}

export function runPrediction(payload: PredictFormPayload): Promise<PredictResponse> {
  const form = new FormData();
  form.append("task_type", payload.taskType);
  if (payload.caseId?.trim()) {
    form.append("case_id", payload.caseId.trim());
  }
  if (payload.patientIdentifier?.trim()) {
    form.append("patient_identifier", payload.patientIdentifier.trim());
  }
  if (payload.demoMode) {
    form.append("demo_mode", "true");
  }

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

// ---------------- AI Clinical Assistant Endpoints ----------------
export function fetchAssistantReport(reportId: string): Promise<ClinicalAssistantReportResponse> {
  return requestJson<ClinicalAssistantReportResponse>(`/assistant/report/${encodeURIComponent(reportId)}`);
}

export function askAssistantAboutCase(
  reportId: string,
  question: string,
  history: AssistantChatMessage[] = []
): Promise<AssistantChatResponse> {
  return requestJson<AssistantChatResponse>(`/assistant/chat/${encodeURIComponent(reportId)}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, history }),
  });
}

export function fetchDemoAssistantReport(demoCaseId: string): Promise<ClinicalAssistantReportResponse> {
  return requestJson<ClinicalAssistantReportResponse>(`/assistant/demo/${encodeURIComponent(demoCaseId)}`);
}

export function askDemoAssistantAboutCase(
  demoCaseId: string,
  question: string,
  history: AssistantChatMessage[] = []
): Promise<AssistantChatResponse> {
  return requestJson<AssistantChatResponse>(`/assistant/demo/chat/${encodeURIComponent(demoCaseId)}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, history }),
  });
}

// ---------------- Phase 8 Research Validation & Dataset Explorer Endpoints ----------------
const _researchMetricsCache = new Map<string, Promise<ResearchMetricsResponse>>();
let _researchComparisonPromise: Promise<ResearchComparisonResponse> | null = null;
let _researchAblationPromise: Promise<ResearchAblationResponse> | null = null;
let _researchMissingModalityPromise: Promise<MissingModalityResponse> | null = null;
let _researchDatasetPromise: Promise<DatasetExplorerResponse> | null = null;

export function fetchResearchMetrics(threshold = 0.5): Promise<ResearchMetricsResponse> {
  const key = threshold.toFixed(3);
  const existing = _researchMetricsCache.get(key);
  if (existing) return existing;
  const req = requestJson<ResearchMetricsResponse>(`/research/metrics?threshold=${encodeURIComponent(key)}`).catch(
    (err) => {
      _researchMetricsCache.delete(key);
      throw err;
    }
  );
  _researchMetricsCache.set(key, req);
  return req;
}

export function fetchResearchComparison(): Promise<ResearchComparisonResponse> {
  if (!_researchComparisonPromise) {
    _researchComparisonPromise = requestJson<ResearchComparisonResponse>("/research/comparison").catch((err) => {
      _researchComparisonPromise = null;
      throw err;
    });
  }
  return _researchComparisonPromise;
}

export function fetchResearchAblation(): Promise<ResearchAblationResponse> {
  if (!_researchAblationPromise) {
    _researchAblationPromise = requestJson<ResearchAblationResponse>("/research/ablation").catch((err) => {
      _researchAblationPromise = null;
      throw err;
    });
  }
  return _researchAblationPromise;
}

export function fetchResearchMissingModality(): Promise<MissingModalityResponse> {
  if (!_researchMissingModalityPromise) {
    _researchMissingModalityPromise = requestJson<MissingModalityResponse>("/research/missing-modality").catch(
      (err) => {
        _researchMissingModalityPromise = null;
        throw err;
      }
    );
  }
  return _researchMissingModalityPromise;
}

export function fetchResearchDataset(): Promise<DatasetExplorerResponse> {
  if (!_researchDatasetPromise) {
    _researchDatasetPromise = requestJson<DatasetExplorerResponse>("/research/dataset").catch((err) => {
      _researchDatasetPromise = null;
      throw err;
    });
  }
  return _researchDatasetPromise;
}

// ---------------- Phase 9 Advanced Explainable AI Endpoints ----------------
export function fetchCounterfactualExplanation(reportId: string): Promise<CounterfactualResponse> {
  return requestJson<CounterfactualResponse>(`/explainability/counterfactual/${encodeURIComponent(reportId)}`);
}

export function runWhatIfSimulation(
  reportId: string,
  payload: SimulationRequest
): Promise<SimulationResponse> {
  return requestJson<SimulationResponse>(`/explainability/simulation/${encodeURIComponent(reportId)}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchModalityImpact(reportId: string): Promise<ModalityImpactResponse> {
  return requestJson<ModalityImpactResponse>(`/explainability/modality-impact/${encodeURIComponent(reportId)}`);
}

// ---------------- Phase 10 Monitoring, Logs, Admin & MLOps ----------------
export function fetchAuditLogs(filters?: {
  level?: string;
  search?: string;
  limit?: number;
}): Promise<AuditLogsResponse> {
  const qs = filters
    ? toQueryString({
        level: filters.level,
        search: filters.search,
        limit: filters.limit != null ? String(filters.limit) : undefined,
      })
    : "";
  return requestJson<AuditLogsResponse>(`/logs${qs}`);
}

export function fetchMonitoringMetrics(): Promise<MonitoringMetricsResponse> {
  return requestJson<MonitoringMetricsResponse>("/monitoring/metrics");
}

export function fetchAdminOverview(): Promise<AdminOverviewResponse> {
  return requestJson<AdminOverviewResponse>("/admin/overview");
}

export async function downloadAdminCsvExport(): Promise<void> {
  const resp = await performFetchWithRetry("/admin/export", { method: "GET" });
  const blob = await resp.blob();
  const url = window.URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = "mammosense_admin_statistics.csv";
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.URL.revokeObjectURL(url);
}

export function fetchMLOpsRegistry(): Promise<MLOpsRegistryResponse> {
  return requestJson<MLOpsRegistryResponse>("/mlops/registry");
}

export function previewMLOpsSwitch(targetModelId: string): Promise<MLOpsSwitchPreviewResponse> {
  return requestJson<MLOpsSwitchPreviewResponse>("/mlops/switch-preview", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ target_model_id: targetModelId }),
  });
}

export function fetchApiVersionInfo(): Promise<ApiVersionInfo> {
  return requestJson<ApiVersionInfo>("/version");
}

// ---------------- Phase 11 Enterprise Hospital SaaS APIs ----------------
export function fetchOrganizations(): Promise<OrganizationSummary[]> {
  return requestJson<OrganizationSummary[]>("/organizations");
}

export function createOrganization(payload: {
  name: string;
  org_type?: string;
  hospital_code: string;
  address?: string;
  contact_info?: string;
  subscription_plan?: string;
}): Promise<OrganizationSummary> {
  return requestJson<OrganizationSummary>("/organizations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function updateOrganization(
  orgId: string,
  payload: { status?: string; subscription_plan?: string; address?: string; contact_info?: string }
): Promise<OrganizationSummary> {
  return requestJson<OrganizationSummary>(`/organizations/${encodeURIComponent(orgId)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchDepartments(orgId?: string): Promise<DepartmentSummary[]> {
  const qs = orgId ? `?organization_id=${encodeURIComponent(orgId)}` : "";
  return requestJson<DepartmentSummary[]>(`/departments${qs}`);
}

export function createDepartment(payload: {
  name: string;
  organization_id?: string;
  head_user_id?: string;
  description?: string;
}): Promise<DepartmentSummary> {
  return requestJson<DepartmentSummary>("/departments", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function deleteDepartment(deptId: string): Promise<{ deleted: boolean; department_id: string }> {
  return requestJson(`/departments/${encodeURIComponent(deptId)}`, { method: "DELETE" });
}

export function assignDepartmentMember(deptId: string, userId: string): Promise<DepartmentSummary> {
  return requestJson<DepartmentSummary>(`/departments/${encodeURIComponent(deptId)}/members`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ user_id: userId }),
  });
}

export function fetchOrganizationUsers(orgId?: string): Promise<OrganizationUserItem[]> {
  const qs = orgId ? `?organization_id=${encodeURIComponent(orgId)}` : "";
  return requestJson<OrganizationUserItem[]>(`/users${qs}`);
}

export function inviteOrganizationUser(payload: {
  name: string;
  email: string;
  password: string;
  role: string;
  organization_id?: string;
  department_id?: string;
}): Promise<OrganizationUserItem> {
  return requestJson<OrganizationUserItem>("/users/invite", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchPermissionsMatrix(): Promise<PermissionMatrixResponse> {
  return requestJson<PermissionMatrixResponse>("/permissions");
}

export function updateRolePermissions(role: string, permissions: string[]): Promise<{ role: string; permissions: string[] }> {
  return requestJson("/permissions/update", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ role, permissions }),
  });
}

export function assignCase(
  caseId: string,
  payload: { assigned_to_user_id: string; department_id?: string; role_focus?: "doctor" | "radiologist" | "nurse"; notes?: string }
): Promise<{ assignment_id: string; case_id: string; assigned_to: string; role_focus: string; workflow_stage: string }> {
  return requestJson(`/cases/${encodeURIComponent(caseId)}/assign`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function reviewCase(
  caseId: string,
  payload: { decision: "under_review" | "approved" | "revision_requested" | "archived"; review_notes: string }
): Promise<{ case_id: string; status: string; workflow_stage: string; reviewed_by: string }> {
  return requestJson(`/cases/${encodeURIComponent(caseId)}/review`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchCaseNotes(caseId: string): Promise<ClinicalNoteItem[]> {
  return requestJson<ClinicalNoteItem[]>(`/cases/${encodeURIComponent(caseId)}/notes`);
}

export function addCaseNote(
  caseId: string,
  payload: { note_type: string; content: string; visibility?: string }
): Promise<ClinicalNoteItem> {
  return requestJson<ClinicalNoteItem>(`/cases/${encodeURIComponent(caseId)}/notes`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchCaseComments(caseId: string): Promise<CaseCommentItem[]> {
  return requestJson<CaseCommentItem[]>(`/cases/${encodeURIComponent(caseId)}/comments`);
}

export function addCaseComment(
  caseId: string,
  payload: { content: string; parent_comment_id?: string; mentions?: string[]; is_internal?: boolean }
): Promise<CaseCommentItem> {
  return requestJson<CaseCommentItem>(`/cases/${encodeURIComponent(caseId)}/comments`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function fetchCaseTimeline(caseId: string): Promise<CaseTimelineEventItem[]> {
  return requestJson<CaseTimelineEventItem[]>(`/cases/${encodeURIComponent(caseId)}/timeline`);
}

export function fetchEnterpriseAuditLogs(filters?: {
  action?: string;
  search?: string;
  organization_id?: string;
  limit?: number;
}): Promise<EnterpriseAuditLogItem[]> {
  const qs = filters
    ? toQueryString({
        action: filters.action,
        search: filters.search,
        organization_id: filters.organization_id,
        limit: filters.limit != null ? String(filters.limit) : undefined,
      })
    : "";
  return requestJson<EnterpriseAuditLogItem[]>(`/audit/logs${qs}`);
}

export function fetchNotifications(limit = 30): Promise<NotificationItem[]> {
  return requestJson<NotificationItem[]>(`/notifications?limit=${limit}`);
}

export function markNotificationRead(notificationId: string): Promise<{ marked_read: boolean }> {
  return requestJson(`/notifications/${encodeURIComponent(notificationId)}/read`, { method: "POST" });
}

export function fetchEnterpriseWorkspace(): Promise<EnterpriseWorkspaceResponse> {
  return requestJson<EnterpriseWorkspaceResponse>("/workspace/enterprise");
}
