import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { ProtectedRoute } from "./components/ProtectedRoute";
import { AuthProvider } from "./context/AuthContext";
import { useHealthStatus } from "./hooks/useHealthStatus";
import { MainLayout } from "./layouts/MainLayout";
import { AnalyzePage } from "./pages/AnalyzePage";
import { ArchitecturePage } from "./pages/ArchitecturePage";
import { CasesPage } from "./pages/CasesPage";
import { ExplainabilityPage } from "./pages/ExplainabilityPage";
import { HomePage } from "./pages/HomePage";
import { LoginPage } from "./pages/LoginPage";
import { PatientsPage } from "./pages/PatientsPage";
import { RegisterPage } from "./pages/RegisterPage";
import { ReportsPage } from "./pages/ReportsPage";
import { ResearchPage } from "./pages/ResearchPage";
import { ResultPage } from "./pages/ResultPage";
import { WorkspacePage } from "./pages/WorkspacePage";

export function App() {
  const { health, healthError, refreshHealth } = useHealthStatus();

  return (
    <ErrorBoundary>
      <AuthProvider>
        <BrowserRouter>
          <MainLayout health={health} healthError={healthError} onRetryHealth={refreshHealth}>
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
              <Route
                path="/analyze"
                element={
                  <ProtectedRoute>
                    <AnalyzePage />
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
              <Route path="/architecture" element={<ArchitecturePage />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </MainLayout>
        </BrowserRouter>
      </AuthProvider>
    </ErrorBoundary>
  );
}

export default App;
