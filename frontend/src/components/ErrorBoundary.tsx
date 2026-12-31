import { Component, useState, type ErrorInfo, type ReactNode } from "react";
import { ENV_CONFIG } from "../utils/env";
import { clearChunkReloadGuard, isChunkLoadError } from "../utils/lazyWithRetry";

interface Props {
  children: ReactNode;
}

interface State {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends Component<Props, State> {
  public state: State = { hasError: false, message: "" };

  public static getDerivedStateFromError(error: Error): State {
    return {
      hasError: true,
      message: error.message || "Unexpected rendering error.",
    };
  }

  public componentDidCatch(error: Error, info: ErrorInfo): void {
    console.error("MammoSense UI ErrorBoundary:", error, info.componentStack);
  }

  public render(): ReactNode {
    if (this.state.hasError) {
      const chunkFailed = isChunkLoadError(this.state.message);
      return (
        <div className="saas-card" style={{ maxWidth: 640, margin: "3rem auto" }} role="alert">
          <h2 className="card-h">
            {chunkFailed
              ? "Application Update Available — Refresh Required"
              : "MammoSense Encountered an Unexpected View Error"}
          </h2>
          <p className="card-sub">
            {chunkFailed
              ? "A newly deployed version of MammoSense updated the page bundle, or a view module failed to load over the network. Reload to fetch the latest interface assets."
              : "The clinical interface recovered safely without crashing. You can reset this view or return to the platform home."}
          </p>
          <div
            style={{
              padding: "0.75rem",
              background: "#fff1f2",
              border: "1px solid #fecdd3",
              borderRadius: "8px",
              fontSize: "0.82rem",
              color: "#991b1b",
              marginBottom: "1rem",
              wordBreak: "break-word",
            }}
          >
            {this.state.message}
          </div>
          <div style={{ display: "flex", gap: "0.65rem", flexWrap: "wrap" }}>
            <button
              type="button"
              className="btn btn-navy"
              onClick={() => {
                clearChunkReloadGuard();
                this.setState({ hasError: false, message: "" });
                window.location.reload();
              }}
            >
              Reload Latest Version
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => {
                clearChunkReloadGuard();
                this.setState({ hasError: false, message: "" });
                window.location.assign("/");
              }}
            >
              Return to MammoSense Home
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

export function RetryableError({
  message,
  onRetry,
  technicalDetail,
}: {
  message: string;
  onRetry: () => void;
  technicalDetail?: string;
}) {
  const [showTech, setShowTech] = useState(false);

  return (
    <div
      className="error-panel"
      role="alert"
      style={{ flexDirection: "column", alignItems: "stretch", gap: "0.65rem" }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: "0.75rem", flexWrap: "wrap" }}>
        <div>
          <strong>API Connection Alert:</strong> {message}
        </div>
        <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
          <button
            type="button"
            className="btn btn-xs"
            onClick={() => setShowTech((prev) => !prev)}
          >
            {showTech ? "Hide Details" : "Technical Details"}
          </button>
          <button type="button" className="btn btn-xs btn-navy" onClick={onRetry}>
            Retry
          </button>
        </div>
      </div>

      {showTech && (
        <div
          style={{
            padding: "0.65rem 0.75rem",
            background: "rgba(255,255,255,0.75)",
            border: "1px solid #fecdd3",
            borderRadius: "8px",
            fontSize: "0.77rem",
            color: "#7f1d1d",
          }}
        >
          <div>
            <strong>Configured API Target:</strong>{" "}
            <code>{ENV_CONFIG.apiBaseUrl || "Not configured (VITE_API_BASE_URL)"}</code>
          </div>
          <div>
            <strong>Timeout Budget:</strong> <code>{ENV_CONFIG.apiTimeoutMs} ms</code>
          </div>
          {technicalDetail && (
            <div style={{ marginTop: "0.25rem", wordBreak: "break-word" }}>
              <strong>Detail:</strong> <code>{technicalDetail}</code>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export function PageSkeleton({ cards = 2 }: { cards?: number }) {
  return (
    <div aria-busy="true" aria-label="Loading content">
      {Array.from({ length: cards }).map((_, idx) => (
        <div className="saas-card" key={idx} style={{ marginBottom: "1rem" }}>
          <div className="skeleton" style={{ height: 22, width: "36%", marginBottom: "0.75rem" }} />
          <div className="skeleton" style={{ height: 14, width: "68%", marginBottom: "1rem" }} />
          <div className="skeleton" style={{ height: 112, width: "100%" }} />
        </div>
      ))}
    </div>
  );
}
