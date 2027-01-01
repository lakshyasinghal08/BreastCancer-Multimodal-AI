import { StatusBadge, type BadgeTone } from "../ui";

interface ResearchMetricTileProps {
  title: string;
  value: string;
  deltaLabel?: string;
  deltaTone?: BadgeTone;
  subtitle: string;
  plainMeaning: string;
}

export function ResearchMetricTile({
  title,
  value,
  deltaLabel,
  deltaTone = "neutral",
  subtitle,
  plainMeaning,
}: ResearchMetricTileProps) {
  return (
    <div
      className="saas-card"
      style={{
        padding: "1rem 1.1rem",
        display: "flex",
        flexDirection: "column",
        gap: "0.45rem",
        background: "#ffffff",
      }}
    >
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: "0.5rem" }}>
        <span style={{ fontSize: "0.78rem", fontWeight: 700, color: "#475569", textTransform: "uppercase", letterSpacing: "0.03em" }}>
          {title}
        </span>
        {deltaLabel && <StatusBadge tone={deltaTone}>{deltaLabel}</StatusBadge>}
      </div>
      <div
        className="tabular-nums"
        style={{ fontSize: "1.65rem", fontWeight: 800, color: "#0f172a", lineHeight: 1.15 }}
      >
        {value}
      </div>
      <div style={{ fontSize: "0.77rem", fontWeight: 600, color: "#334155" }}>{subtitle}</div>
      <p style={{ margin: 0, fontSize: "0.78rem", color: "#64748b", lineHeight: 1.4 }}>{plainMeaning}</p>
    </div>
  );
}
