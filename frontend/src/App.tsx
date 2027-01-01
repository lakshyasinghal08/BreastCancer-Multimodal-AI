import { Suspense } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { ErrorBoundary, PageSkeleton } from "./components/ErrorBoundary";
import { ProtectedRoute } from "./components/ProtectedRoute";
import { AuthProvider } from "./context/AuthContext";
import { ToastProvider } from "./context/ToastContext";
import { useHealthStatus } from "./hooks/useHealthStatus";
import { MainLayout } from "./layouts/MainLayout";
import { lazyWithRetry } from "./utils/lazyWithRetry";

const HomePage = lazyWithRetry(() => import("./pages/HomePage").then((m) => ({ default: m.HomePage })));
const LoginPage = lazyWithRetry(() => import("./pages/LoginPage").then((m) => ({ default: m.LoginPage })));
const RegisterPage = lazyWithRetry(() => import("./pages/RegisterPage").then((m) => ({ default: m.RegisterPage })));
const WorkspacePage = lazyWithRetry(() => import("./pages/WorkspacePage").then((m) => ({ default: m.WorkspacePage })));
const PatientsPage = lazyWithRetry(() => import("./pages/PatientsPage").then((m) => ({ default: m.PatientsPage })));
const DemoPatientsPage = lazyWithRetry(() =>
  import("./pages/DemoPatientsPage").then((m) => ({ default: m.DemoPatientsPage }))
);
const CasesPage = lazyWithRetry(() => import("./pages/CasesPage").then((m) => ({ default: m.CasesPage })));
const AnalyzePage = lazyWithRetry(() => import("./pages/AnalyzePage").then((m) => ({ default: m.AnalyzePage })));
const ReportsPage = lazyWithRetry(() => import("./pages/ReportsPage").then((m) => ({ default: m.ReportsPage })));
const ResultPage = lazyWithRetry(() => import("./pages/ResultPage").then((m) => ({ default: m.ResultPage })));
const ExplainabilityPage = lazyWithRetry(() =>
  import("./pages/ExplainabilityPage").then((m) => ({ default: m.ExplainabilityPage }))
);
const ResearchPage = lazyWithRetry(() => import("./pages/ResearchPage").then((m) => ({ default: m.ResearchPage })));
const ResearchDashboardPage = lazyWithRetry(() =>
  import("./pages/ResearchDashboardPage").then((m) => ({ default: m.ResearchDashboardPage }))
);
const DatasetExplorerPage = lazyWithRetry(() =>
  import("./pages/DatasetExplorerPage").then((m) => ({ default: m.DatasetExplorerPage }))
);
const AdvancedExplainabilityPage = lazyWithRetry(() =>
  import("./pages/AdvancedExplainabilityPage").then((m) => ({ default: m.AdvancedExplainabilityPage }))
);
const ArchitecturePage = lazyWithRetry(() =>
  import("./pages/ArchitecturePage").then((m) => ({ default: m.ArchitecturePage }))
);
const SystemStatusPage = lazyWithRetry(() =>
  import("./pages/SystemStatusPage").then((m) => ({ default: m.SystemStatusPage }))
);
const MonitoringPage = lazyWithRetry(() =>
  import("./pages/MonitoringPage").then((m) => ({ default: m.MonitoringPage }))
);
const AdminDashboardPage = lazyWithRetry(() =>
  import("./pages/AdminDashboardPage").then((m) => ({ default: m.AdminDashboardPage }))
);
const LogsPage = lazyWithRetry(() =>
  import("./pages/LogsPage").then((m) => ({ default: m.LogsPage }))
);
const MLOpsPage = lazyWithRetry(() =>
  import("./pages/MLOpsPage").then((m) => ({ default: m.MLOpsPage }))
);
const NotFoundPage = lazyWithRetry(() =>
  import("./pages/NotFoundPage").then((m) => ({ default: m.NotFoundPage }))
);
const ProfilePage = lazyWithRetry(() =>
  import("./pages/ProfilePage").then((m) => ({ default: m.ProfilePage }))
);
const OrganizationDashboardPage = lazyWithRetry(() =>
  import("./features/organization/OrganizationDashboardPage").then((m) => ({ default: m.OrganizationDashboardPage }))
);
const DepartmentsPage = lazyWithRetry(() =>
  import("./features/organization/DepartmentsPage").then((m) => ({ default: m.DepartmentsPage }))
);
const UserManagementPage = lazyWithRetry(() =>
  import("./features/organization/UserManagementPage").then((m) => ({ default: m.UserManagementPage }))
);
const RolePermissionsPage = lazyWithRetry(() =>
  import("./features/organization/RolePermissionsPage").then((m) => ({ default: m.RolePermissionsPage }))
);
const EnterpriseAuditDashboardPage = lazyWithRetry(() =>
  import("./features/audit/EnterpriseAuditDashboardPage").then((m) => ({ default: m.EnterpriseAuditDashboardPage }))
);

export function App() {
  const { health, healthError, refreshHealth } = useHealthStatus();

  return (
    <ErrorBoundary>
      <ToastProvider>
        <AuthProvider>
          <BrowserRouter>
            <MainLayout health={health} healthError={healthError} onRetryHealth={refreshHealth}>
              <Suspense fallback={<PageSkeleton cards={3} />}>
                <Routes>
                  <Route path="/" element={<HomePage />} />
                  <Route path="/login" element={<LoginPage />} />
                  <Route path="/register" element={<RegisterPage />} />
                  <Route
                    path="/workspace"
                    element={
                      <ProtectedRoute>
                        <WorkspacePage />
                      </ProtectedRoute>
                    }
                  />
                  <Route
                    path="/patients"
                    element={
                      <ProtectedRoute>
                        <PatientsPage />
                      </ProtectedRoute>
                    }
                  />
                  <Route
                    path="/cases"
                    element={
                      <ProtectedRoute>
                        <CasesPage />
                      </ProtectedRoute>
                    }
                  />
                  <Route path="/analyze" element={<AnalyzePage />} />
                  <Route path="/demo-patients" element={<DemoPatientsPage />} />
                  <Route path="/results" element={<Navigate to="/results/demo" replace />} />
                  <Route path="/results/demo" element={<ResultPage />} />
                  <Route path="/explainability" element={<Navigate to="/explainability/demo" replace />} />
                  <Route path="/explainability/demo" element={<ExplainabilityPage />} />
                  <Route path="/advanced-explainability" element={<Navigate to="/advanced-explainability/demo" replace />} />
                  <Route path="/advanced-explainability/demo" element={<AdvancedExplainabilityPage />} />
                  <Route
                    path="/advanced-explainability/:reportId"
                    element={
                      <ProtectedRoute>
                        <AdvancedExplainabilityPage />
                      </ProtectedRoute>
                    }
                  />
                  <Route
                    path="/reports"
                    element={
                      <ProtectedRoute>
                        <ReportsPage />
                      </ProtectedRoute>
                    }
                  />
                  <Route
                    path="/results/:reportId"
                    element={
                      <ProtectedRoute>
                        <ResultPage />
                      </ProtectedRoute>
                    }
                  />
                  <Route
                    path="/explainability/:reportId"
                    element={
                      <ProtectedRoute>
                        <ExplainabilityPage />
                      </ProtectedRoute>
                    }
                  />
                  <Route path="/research" element={<ResearchPage />} />
                  <Route path="/research-dashboard" element={<ResearchDashboardPage />} />
                  <Route path="/dataset-explorer" element={<DatasetExplorerPage />} />
                  <Route path="/architecture" element={<ArchitecturePage />} />
                  <Route path="/system-status" element={<SystemStatusPage />} />
                  <Route path="/mlops" element={<MLOpsPage />} />
                  <Route
                    path="/monitoring"
                    element={
                      <ProtectedRoute>
                        <MonitoringPage />
                      </ProtectedRoute>
                    }
                  />
                  <Route
                    path="/admin"
                    element={
                      <ProtectedRoute>
                        <AdminDashboardPage />
                      </ProtectedRoute>
                    }
                  />
                  <Route
                    path="/logs"
                    element={
                      <ProtectedRoute>
                        <LogsPage />
                      </ProtectedRoute>
                    }
                  />
                  <Route
                    path="/organization"
                    element={
                      <ProtectedRoute>
                        <OrganizationDashboardPage />
                      </ProtectedRoute>
                    }
                  />
                  <Route
                    path="/departments"
                    element={
                      <ProtectedRoute>
                        <DepartmentsPage />
                      </ProtectedRoute>
                    }
                  />
                  <Route
                    path="/users"
                    element={
                      <ProtectedRoute>
                        <UserManagementPage />
                      </ProtectedRoute>
                    }
                  />
                  <Route
                    path="/roles"
                    element={
                      <ProtectedRoute>
                        <RolePermissionsPage />
                      </ProtectedRoute>
                    }
                  />
                  <Route
                    path="/audit"
                    element={
                      <ProtectedRoute>
                        <EnterpriseAuditDashboardPage />
                      </ProtectedRoute>
                    }
                  />
                  <Route
                    path="/profile"
                    element={
                      <ProtectedRoute>
                        <ProfilePage />
                      </ProtectedRoute>
                    }
                  />
                  <Route path="*" element={<NotFoundPage />} />
                </Routes>
              </Suspense>
            </MainLayout>
          </BrowserRouter>
        </AuthProvider>
      </ToastProvider>
    </ErrorBoundary>
  );
}

export default App;
