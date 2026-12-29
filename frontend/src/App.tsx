import { lazy, Suspense } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { ErrorBoundary, PageSkeleton } from "./components/ErrorBoundary";
import { ProtectedRoute } from "./components/ProtectedRoute";
import { AuthProvider } from "./context/AuthContext";
import { ToastProvider } from "./context/ToastContext";
import { useHealthStatus } from "./hooks/useHealthStatus";
import { MainLayout } from "./layouts/MainLayout";

const HomePage = lazy(() => import("./pages/HomePage").then((m) => ({ default: m.HomePage })));
const LoginPage = lazy(() => import("./pages/LoginPage").then((m) => ({ default: m.LoginPage })));
const RegisterPage = lazy(() => import("./pages/RegisterPage").then((m) => ({ default: m.RegisterPage })));
const WorkspacePage = lazy(() => import("./pages/WorkspacePage").then((m) => ({ default: m.WorkspacePage })));
const PatientsPage = lazy(() => import("./pages/PatientsPage").then((m) => ({ default: m.PatientsPage })));
const CasesPage = lazy(() => import("./pages/CasesPage").then((m) => ({ default: m.CasesPage })));
const AnalyzePage = lazy(() => import("./pages/AnalyzePage").then((m) => ({ default: m.AnalyzePage })));
const ReportsPage = lazy(() => import("./pages/ReportsPage").then((m) => ({ default: m.ReportsPage })));
const ResultPage = lazy(() => import("./pages/ResultPage").then((m) => ({ default: m.ResultPage })));
const ExplainabilityPage = lazy(() =>
  import("./pages/ExplainabilityPage").then((m) => ({ default: m.ExplainabilityPage }))
);
const ResearchPage = lazy(() => import("./pages/ResearchPage").then((m) => ({ default: m.ResearchPage })));
const ArchitecturePage = lazy(() =>
  import("./pages/ArchitecturePage").then((m) => ({ default: m.ArchitecturePage }))
);
const SystemStatusPage = lazy(() =>
  import("./pages/SystemStatusPage").then((m) => ({ default: m.SystemStatusPage }))
);
const ProfilePage = lazy(() =>
  import("./pages/ProfilePage").then((m) => ({ default: m.ProfilePage }))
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
                  <Route path="/results" element={<Navigate to="/results/demo" replace />} />
                  <Route path="/results/demo" element={<ResultPage />} />
                  <Route path="/explainability" element={<Navigate to="/explainability/demo" replace />} />
                  <Route path="/explainability/demo" element={<ExplainabilityPage />} />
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
                  <Route path="/architecture" element={<ArchitecturePage />} />
                  <Route path="/system-status" element={<SystemStatusPage />} />
                  <Route
                    path="/profile"
                    element={
                      <ProtectedRoute>
                        <ProfilePage />
                      </ProtectedRoute>
                    }
                  />
                  <Route path="*" element={<Navigate to="/" replace />} />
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
