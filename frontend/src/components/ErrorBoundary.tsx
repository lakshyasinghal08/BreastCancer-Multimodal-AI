import { Component, type ErrorInfo, type ReactNode } from "react";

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
      return (
        <div className="card" style={{ maxWidth: 620, margin: "3rem auto" }} role="alert">
          <h2 className="card-title">MammoSense Encountered an Unexpected View Error</h2>
          <p className="card-desc">
            The interface recovered safely without crashing. You can reset the view below or return to Home.
          </p>
          <div style={{ fontSize: "0.82rem", color: "#991b1b", marginBottom: "1rem" }}>
            {this.state.message}
          </div>
          <button
            type="button"
            className="btn btn-navy"
            onClick={() => {
              this.setState({ hasError: false, message: "" });
              window.location.assign("/");
            }}
          >
            Return to MammoSense Home
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}

export function RetryableError({
  message,
  onRetry,
}: {
  message: string;
  onRetry: () => void;
}) {
  return (
    <div className="error-panel" role="alert">
      <div>
        <strong>Connection Issue:</strong> {message}. Verify the FastAPI server is running on{" "}
        <code>http://127.0.0.1:8000</code>.
      </div>
      <button type="button" className="btn btn-xs" onClick={onRetry}>
        Retry Connection
      </button>
    </div>
  );
}

export function PageSkeleton({ cards = 2 }: { cards?: number }) {
  return (
    <div>
      {Array.from({ length: cards }).map((_, idx) => (
        <div className="card" key={idx}>
          <div className="skeleton" style={{ height: 22, width: "36%", marginBottom: "0.75rem" }} />
          <div className="skeleton" style={{ height: 14, width: "68%", marginBottom: "1rem" }} />
          <div className="skeleton" style={{ height: 120, width: "100%" }} />
        </div>
      ))}
    </div>
  );
}
