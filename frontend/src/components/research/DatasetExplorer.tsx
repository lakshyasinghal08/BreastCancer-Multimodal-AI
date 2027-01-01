import type { DatasetExplorerResponse } from "../../types";
import { StatusBadge } from "../ui";

export function DatasetExplorer({ data }: { data: DatasetExplorerResponse }) {
  const maxPatients = Math.max(...data.modality_breakdown.map((m) => m.unique_patients), 1);

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1.25rem" }}>
      <div
        style={{
          border: "1px solid #bae6fd",
          background: "#f0f9ff",
          borderRadius: 10,
          padding: "0.75rem 1rem",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "0.5rem",
        }}
      >
        <div style={{ fontSize: "0.82rem", color: "#0c4a6e" }}>
          <strong>Privacy &amp; Leakage Guarantee:</strong> {data.privacy_notice}
        </div>
        <StatusBadge tone="success">
          Train/Val/Test Overlap: {data.split_overlaps.train_val ?? 0} / {data.split_overlaps.train_test ?? 0} /{" "}
          {data.split_overlaps.val_test ?? 0}
        </StatusBadge>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(185px, 1fr))", gap: "0.75rem" }}>
        <div className="saas-card" style={{ padding: "0.85rem 1rem" }}>
          <div style={{ fontSize: "0.72rem", fontWeight: 700, color: "#64748b", textTransform: "uppercase" }}>
            Clean Patients Locked
          </div>
          <div className="tabular-nums" style={{ fontSize: "1.55rem", fontWeight: 800, color: "#0f172a" }}>
            {data.total_unique_clean_patients.toLocaleString()}
          </div>
          <div style={{ fontSize: "0.74rem", color: "#475569" }}>
            Train {data.split_patients.train?.toLocaleString()} &bull; Val {data.split_patients.val?.toLocaleString()} &bull; Test{" "}
            {data.split_patients.test?.toLocaleString()}
          </div>
        </div>

        <div className="saas-card" style={{ padding: "0.85rem 1rem" }}>
          <div style={{ fontSize: "0.72rem", fontWeight: 700, color: "#64748b", textTransform: "uppercase" }}>
            Verified Readable Samples
          </div>
          <div className="tabular-nums" style={{ fontSize: "1.55rem", fontWeight: 800, color: "#0f4c81" }}>
            {data.total_readable_samples.toLocaleString()}
          </div>
          <div style={{ fontSize: "0.74rem", color: "#475569" }}>
            {data.excluded_records_count} corrupt/ambiguous records quarantined
          </div>
        </div>

        <div className="saas-card" style={{ padding: "0.85rem 1rem" }}>
          <div style={{ fontSize: "0.72rem", fontWeight: 700, color: "#64748b", textTransform: "uppercase" }}>
            TCGA 5-Fold Cross-Val
          </div>
          <div className="tabular-nums" style={{ fontSize: "1.55rem", fontWeight: 800, color: "#059669" }}>
            122 Paired Patients
          </div>
          <div style={{ fontSize: "0.74rem", color: "#475569" }}>
            Folds: {Object.entries(data.tcga_5fold_patients).map(([k, v]) => `${k.replace("fold_", "F")}:${v}`).join(" · ")}
          </div>
        </div>

        <div className="saas-card" style={{ padding: "0.85rem 1rem" }}>
          <div style={{ fontSize: "0.72rem", fontWeight: 700, color: "#64748b", textTransform: "uppercase" }}>
            Namespace Collisions Prevented
          </div>
          <div className="tabular-nums" style={{ fontSize: "1.55rem", fontWeight: 800, color: "#0f172a" }}>
            {data.raw_numeric_collisions_prevented.length}
          </div>
          <div style={{ fontSize: "0.74rem", color: "#475569" }}>
            Raw IDs caught: {data.raw_numeric_collisions_prevented.join(", ") || "None"}
          </div>
        </div>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(310px, 1fr))", gap: "1rem" }}>
        <div style={{ border: "1px solid #e2e8f0", borderRadius: 12, padding: "1rem", background: "#ffffff" }}>
          <h4 style={{ margin: "0 0 0.65rem", fontSize: "0.94rem", color: "#0f172a" }}>
            7-Modality Availability Breakdown
          </h4>
          <div style={{ display: "flex", flexDirection: "column", gap: "0.65rem" }}>
            {data.modality_breakdown.map((m) => (
              <div key={m.modality_key}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.79rem", marginBottom: 3 }}>
                  <span style={{ fontWeight: 600, color: "#0f172a" }}>{m.display_name}</span>
                  <span className="tabular-nums" style={{ fontWeight: 700, color: "#0f4c81" }}>
                    {m.unique_patients.toLocaleString()} pts ({m.pct_of_patients.toFixed(1)}%)
                  </span>
                </div>
                <div style={{ height: 7, background: "#f1f5f9", borderRadius: 99, overflow: "hidden" }}>
                  <div
                    style={{
                      width: `${Math.max(4, (m.unique_patients / maxPatients) * 100)}%`,
                      height: "100%",
                      background: "#0f4c81",
                      borderRadius: 99,
                    }}
                  />
                </div>
                <div className="tabular-nums" style={{ fontSize: "0.71rem", color: "#64748b", marginTop: 2 }}>
                  Samples: {m.readable_samples.toLocaleString()} &bull; Splits: {m.train_patients}/{m.val_patients}/{m.test_patients} &bull; {m.task_type}
                </div>
              </div>
            ))}
          </div>
        </div>

        <div style={{ border: "1px solid #e2e8f0", borderRadius: 12, padding: "1rem", background: "#ffffff" }}>
          <h4 style={{ margin: "0 0 0.55rem", fontSize: "0.94rem", color: "#0f172a" }}>
            Modality Pairing Cardinality (k=1 to k=7)
          </h4>
          <p style={{ margin: "0 0 0.65rem", fontSize: "0.78rem", color: "#64748b" }}>
            Exact observed missing-modality distribution: 122 TCGA patients have 2&ndash;4 paired modalities while screening cohorts are k=1 (never artificially paired).
          </p>
          <div style={{ overflowX: "auto" }}>
            <table className="data-table tabular-nums" style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.78rem" }}>
              <thead>
                <tr style={{ background: "#f8fafc", textAlign: "left" }}>
                  <th style={{ padding: "0.45rem 0.6rem" }}>Cardinality</th>
                  <th style={{ padding: "0.45rem 0.6rem" }}>Cohort</th>
                  <th style={{ padding: "0.45rem 0.6rem" }}>Patients</th>
                  <th style={{ padding: "0.45rem 0.6rem" }}>Train / Val / Test</th>
                  <th style={{ padding: "0.45rem 0.6rem" }}>Share</th>
                </tr>
              </thead>
              <tbody>
                {data.pairing_cardinality.map((p) => (
                  <tr key={p.modality_cardinality_k} style={{ borderTop: "1px solid #e2e8f0" }}>
                    <td style={{ padding: "0.45rem 0.6rem", fontWeight: 700 }}>{p.label}</td>
                    <td style={{ padding: "0.45rem 0.6rem", color: "#475569" }}>{p.cohort}</td>
                    <td style={{ padding: "0.45rem 0.6rem", fontWeight: 700 }}>{p.patient_count.toLocaleString()}</td>
                    <td style={{ padding: "0.45rem 0.6rem" }}>
                      {p.train_count} / {p.val_count} / {p.test_count}
                    </td>
                    <td style={{ padding: "0.45rem 0.6rem" }}>{p.pct_of_cohort.toFixed(2)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      <div style={{ border: "1px solid #e2e8f0", borderRadius: 12, padding: "1rem", background: "#ffffff" }}>
        <h4 style={{ margin: "0 0 0.55rem", fontSize: "0.94rem", color: "#0f172a" }}>
          Evaluated Target Class Distributions Across Cohorts
        </h4>
        <div style={{ overflowX: "auto" }}>
          <table className="data-table tabular-nums" style={{ width: "100%", borderCollapse: "collapse", fontSize: "0.8rem" }}>
            <thead>
              <tr style={{ background: "#f8fafc", textAlign: "left" }}>
                <th style={{ padding: "0.55rem 0.7rem" }}>Cohort</th>
                <th style={{ padding: "0.55rem 0.7rem" }}>Prediction Target</th>
                <th style={{ padding: "0.55rem 0.7rem" }}>Positive Class</th>
                <th style={{ padding: "0.55rem 0.7rem" }}>Negative Class</th>
                <th style={{ padding: "0.55rem 0.7rem" }}>Positive Rate</th>
              </tr>
            </thead>
            <tbody>
              {data.class_distributions.map((c) => (
                <tr key={c.cohort_name} style={{ borderTop: "1px solid #e2e8f0" }}>
                  <td style={{ padding: "0.55rem 0.7rem", fontWeight: 600, color: "#0f172a" }}>{c.cohort_name}</td>
                  <td style={{ padding: "0.55rem 0.7rem", color: "#475569" }}>{c.task_type}</td>
                  <td style={{ padding: "0.55rem 0.7rem" }}>
                    {c.positive_label}: <strong>{c.positive_count}</strong>
                  </td>
                  <td style={{ padding: "0.55rem 0.7rem" }}>
                    {c.negative_label}: <strong>{c.negative_count}</strong>
                  </td>
                  <td style={{ padding: "0.55rem 0.7rem", fontWeight: 700, color: "#0f4c81" }}>
                    {c.positive_rate_pct.toFixed(1)}% (n={c.total_evaluated})
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
