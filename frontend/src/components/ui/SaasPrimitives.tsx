import { useEffect, useState, type ReactNode } from "react";
import { RetryableError, PageSkeleton } from "../ErrorBoundary";

export type BadgeTone = "neutral" | "info" | "success" | "warning" | "danger";

export function SaasCard({
  children,
  className = "",
  highlight = false,
  id,
}: {
  children: ReactNode;
  className?: string;
  highlight?: boolean;
  id?: string;
}) {
  return (
    <section
      id={id}
      className={`saas-card ds-card ${highlight ? "is-highlighted" : ""} ${className}`.trim()}
    >
      {children}
    </section>
  );
}

export function StatusBadge({
  children,
  tone = "neutral",
  title,
}: {
  children: ReactNode;
  tone?: BadgeTone;
  title?: string;
}) {
  return (
    <span className={`ds-badge tone-${tone}`} title={title}>
      {children}
    </span>
  );
}

export function MetricCard({
  label,
  value,
  subtext,
  tone = "neutral",
  badge,
  tooltip,
}: {
  label: string;
  value: ReactNode;
  subtext?: string;
  tone?: BadgeTone;
  badge?: string;
  tooltip?: string;
}) {
  return (
    <div className={`saas-card stat-mini-card ds-metric-card tone-${tone}`}>
      <div className="ds-metric-top">
        <span className="stat-mini-label">{label}</span>
        <div style={{ display: "inline-flex", alignItems: "center", gap: "0.35rem" }}>
          {badge && <StatusBadge tone={tone}>{badge}</StatusBadge>}
          {tooltip && <InfoTooltip text={tooltip} label={`About ${label}`} />}
        </div>
      </div>
      <div className="stat-mini-value tabular-nums">{value}</div>
      {subtext && <div className="ds-metric-sub">{subtext}</div>}
    </div>
  );
}

export function LoadingSkeleton({ cards = 3 }: { cards?: number }) {
  return <PageSkeleton cards={cards} />;
}

export function EmptyState({
  title,
  description,
  action,
  icon = "○",
}: {
  title: string;
  description: string;
  action?: ReactNode;
  icon?: string;
}) {
  return (
    <div className="empty-state-box ds-empty-state">
      <div className="ds-empty-icon" aria-hidden="true">
        {icon}
      </div>
      <div className="ds-empty-title">{title}</div>
      <p className="ds-empty-desc">{description}</p>
      {action && <div className="ds-empty-action">{action}</div>}
    </div>
  );
}

export function ErrorState({
  message,
  onRetry,
  technicalDetail,
}: {
  message: string;
  onRetry: () => void;
  technicalDetail?: string;
}) {
  return <RetryableError message={message} onRetry={onRetry} technicalDetail={technicalDetail} />;
}

export function SectionHeader({
  eyebrow,
  title,
  subtitle,
  actions,
}: {
  eyebrow?: ReactNode;
  title: string;
  subtitle?: ReactNode;
  actions?: ReactNode;
}) {
  return (
    <div className="workspace-header ds-section-header">
      <div>
        {eyebrow && (
          <div className="hero-pill" style={{ marginBottom: "0.45rem" }}>
            {eyebrow}
          </div>
        )}
        <h1 className="ds-page-title">{title}</h1>
        {subtitle && <p className="card-sub ds-page-sub">{subtitle}</p>}
      </div>
      {actions && <div className="ds-header-actions">{actions}</div>}
    </div>
  );
}

export function InfoTooltip({
  text,
  label = "More information",
}: {
  text: string;
  label?: string;
}) {
  const [open, setOpen] = useState(false);

  return (
    <span
      className="ds-tooltip-wrap"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      <button
        type="button"
        className="ds-tooltip-trigger"
        aria-label={label}
        aria-expanded={open}
        onClick={(e) => {
          e.stopPropagation();
          setOpen((v) => !v);
        }}
        onBlur={() => setOpen(false)}
      >
        ?
      </button>
      {open && (
        <span className="ds-tooltip-popover" role="tooltip">
          {text}
        </span>
      )}
    </span>
  );
}

export function ModalDialog({
  open,
  title,
  subtitle,
  onClose,
  children,
  footer,
}: {
  open: boolean;
  title: string;
  subtitle?: string;
  onClose: () => void;
  children: ReactNode;
  footer?: ReactNode;
}) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div
      className="ds-modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={title}
      onClick={onClose}
    >
      <div className="ds-modal-panel" onClick={(e) => e.stopPropagation()}>
        <div className="ds-modal-header">
          <div>
            <h2 className="card-h" style={{ margin: 0 }}>{title}</h2>
            {subtitle && <p className="card-sub" style={{ margin: "0.2rem 0 0 0" }}>{subtitle}</p>}
          </div>
          <button type="button" className="btn btn-xs" onClick={onClose} aria-label="Close dialog">
            ✕
          </button>
        </div>
        <div className="ds-modal-body">{children}</div>
        {footer && <div className="ds-modal-footer">{footer}</div>}
      </div>
    </div>
  );
}

export function ConfirmDialog({
  open,
  title,
  message,
  confirmLabel = "Confirm",
  cancelLabel = "Cancel",
  danger = false,
  busy = false,
  onConfirm,
  onCancel,
}: {
  open: boolean;
  title: string;
  message: string;
  confirmLabel?: string;
  cancelLabel?: string;
  danger?: boolean;
  busy?: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  return (
    <ModalDialog
      open={open}
      title={title}
      onClose={onCancel}
      footer={
        <div style={{ display: "flex", justifyContent: "flex-end", gap: "0.5rem" }}>
          <button type="button" className="btn" disabled={busy} onClick={onCancel}>
            {cancelLabel}
          </button>
          <button
            type="button"
            className={danger ? "btn ds-btn-danger" : "btn btn-navy"}
            disabled={busy}
            onClick={onConfirm}
          >
            {busy ? "Working..." : confirmLabel}
          </button>
        </div>
      }
    >
      <p style={{ margin: 0, fontSize: "0.88rem", color: "#334155", lineHeight: 1.55 }}>{message}</p>
    </ModalDialog>
  );
}

export interface TimelineItem {
  id: string;
  title: string;
  subtitle?: string;
  timestamp: string;
  badge?: string;
  tone?: BadgeTone;
  action?: ReactNode;
}

export function WorkflowTimeline({
  items,
  emptyTitle = "No Activity Yet",
  emptyDescription = "Events will appear chronologically as workflows run.",
}: {
  items: TimelineItem[];
  emptyTitle?: string;
  emptyDescription?: string;
}) {
  if (items.length === 0) {
    return <EmptyState title={emptyTitle} description={emptyDescription} />;
  }

  return (
    <ol className="ds-timeline">
      {items.map((item) => (
        <li key={item.id} className="ds-timeline-item">
          <span className={`ds-timeline-dot tone-${item.tone ?? "neutral"}`} aria-hidden="true" />
          <div className="ds-timeline-content">
            <div className="ds-timeline-top">
              <strong style={{ fontSize: "0.87rem", color: "#0f172a" }}>{item.title}</strong>
              <div style={{ display: "inline-flex", alignItems: "center", gap: "0.4rem", flexWrap: "wrap" }}>
                {item.badge && <StatusBadge tone={item.tone ?? "neutral"}>{item.badge}</StatusBadge>}
                <span className="tabular-nums" style={{ fontSize: "0.74rem", color: "#64748b" }}>
                  {item.timestamp}
                </span>
              </div>
            </div>
            {item.subtitle && (
              <div style={{ fontSize: "0.79rem", color: "#475569", marginTop: "0.18rem" }}>
                {item.subtitle}
              </div>
            )}
            {item.action && <div style={{ marginTop: "0.35rem" }}>{item.action}</div>}
          </div>
        </li>
      ))}
    </ol>
  );
}

export function DataVizCard({
  title,
  subtitle,
  badge,
  children,
}: {
  title: string;
  subtitle?: string;
  badge?: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="saas-card ds-viz-card">
      <div className="ds-viz-header">
        <div>
          <h2 className="card-h" style={{ margin: 0 }}>{title}</h2>
          {subtitle && <p className="card-sub" style={{ margin: "0.2rem 0 0 0" }}>{subtitle}</p>}
        </div>
        {badge}
      </div>
      <div className="ds-viz-body">{children}</div>
    </div>
  );
}
