import { useCallback, useEffect, useState, type FormEvent } from "react";
import { SaasCard, StatusBadge } from "../../components/ui";
import { useAuth } from "../../hooks/useAuth";
import { useToast } from "../../hooks/useToast";
import {
  assignCase,
  fetchCaseTimeline,
  fetchDepartments,
  fetchOrganizationUsers,
  reviewCase,
} from "../../services/api";
import type {
  CaseDetailResponse,
  CaseTimelineEventItem,
  DepartmentSummary,
  OrganizationUserItem,
} from "../../types";

const LIFECYCLE_STEPS = ["NEW", "ASSIGNED", "AI_COMPLETED", "UNDER_REVIEW", "APPROVED", "ARCHIVED"];

export function CaseWorkflowPanel({
  caseDetail,
  onCaseUpdated,
}: {
  caseDetail: CaseDetailResponse;
  onCaseUpdated: () => void;
}) {
  const { user } = useAuth();
  const { showToast } = useToast();
  const [timeline, setTimeline] = useState<CaseTimelineEventItem[]>([]);
  const [staff, setStaff] = useState<OrganizationUserItem[]>([]);
  const [depts, setDepts] = useState<DepartmentSummary[]>([]);

  const [assigneeId, setAssigneeId] = useState("");
  const [deptId, setDeptId] = useState(caseDetail.department_id ?? "");
  const [roleFocus, setRoleFocus] = useState<"doctor" | "radiologist" | "nurse">("doctor");
  const [assignNote, setAssignNote] = useState("");

  const [decision, setDecision] = useState<"under_review" | "approved" | "revision_requested" | "archived">("under_review");
  const [reviewNotes, setReviewNotes] = useState("");
  const [submittingAssign, setSubmittingAssign] = useState(false);
  const [submittingReview, setSubmittingReview] = useState(false);

  const loadWorkflow = useCallback(async () => {
    try {
      const [tl, users, dpts] = await Promise.all([
        fetchCaseTimeline(caseDetail.id),
        fetchOrganizationUsers(),
        fetchDepartments(),
      ]);
      setTimeline(tl);
      setStaff(users);
      setDepts(dpts);
    } catch {
      // Non-fatal partial load
    }
  }, [caseDetail.id]);

  useEffect(() => {
    void loadWorkflow();
  }, [loadWorkflow]);

  const canAssign = Boolean(user?.permissions?.includes("ASSIGN_CASE") || user?.role === "admin" || user?.role === "org_admin" || user?.role === "super_admin");
  const canReview = Boolean(user?.permissions?.includes("REVIEW_CASE") || user?.permissions?.includes("APPROVE_CASE") || user?.role === "doctor" || user?.role === "radiologist");

  const handleAssign = async (e: FormEvent) => {
    e.preventDefault();
    if (!assigneeId) return;
    setSubmittingAssign(true);
    try {
      await assignCase(caseDetail.id, {
        assigned_to_user_id: assigneeId,
        department_id: deptId || undefined,
        role_focus: roleFocus,
        notes: assignNote.trim() || undefined,
      });
      setAssignNote("");
      await loadWorkflow();
      onCaseUpdated();
      showToast("Case assigned successfully.", "success");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Failed to assign case.", "error");
    } finally {
      setSubmittingAssign(false);
    }
  };

  const handleReview = async (e: FormEvent) => {
    e.preventDefault();
    if (reviewNotes.trim().length < 2) return;
    setSubmittingReview(true);
    try {
      await reviewCase(caseDetail.id, { decision, review_notes: reviewNotes.trim() });
      setReviewNotes("");
      await loadWorkflow();
      onCaseUpdated();
      showToast(`Case review recorded (${decision}).`, "success");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Review submission failed.", "error");
    } finally {
      setSubmittingReview(false);
    }
  };

  const currentStage = (caseDetail.workflow_stage || "NEW").toUpperCase();
  const stageIdx = Math.max(0, LIFECYCLE_STEPS.indexOf(currentStage));

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1rem", marginTop: "1rem" }}>
      <SaasCard>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem", marginBottom: "0.8rem" }}>
          <h3 style={{ margin: 0, fontSize: "0.98rem" }}>Clinical Case Lifecycle Stage</h3>
          <StatusBadge tone={currentStage === "APPROVED" ? "success" : "info"}>{currentStage}</StatusBadge>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(110px, 1fr))", gap: "0.45rem" }}>
          {LIFECYCLE_STEPS.map((st, idx) => {
            const done = idx <= stageIdx;
            return (
              <div
                key={st}
                style={{
                  padding: "0.45rem 0.5rem",
                  borderRadius: "8px",
                  fontSize: "0.72rem",
                  fontWeight: 700,
                  textAlign: "center",
                  background: done ? "#eff6ff" : "#f8fafc",
                  color: done ? "#1d4ed8" : "#94a3b8",
                  border: `1px solid ${done ? "#93c5fd" : "#e2e8f0"}`,
                }}
              >
                {st.replace("_", " ")}
              </div>
            );
          })}
        </div>
      </SaasCard>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(280px, 1fr))", gap: "1rem" }}>
        {canAssign && (
          <SaasCard>
            <h3 style={{ margin: "0 0 0.65rem", fontSize: "0.95rem" }}>Assign Case Specialist</h3>
            <form onSubmit={(e) => void handleAssign(e)} style={{ display: "flex", flexDirection: "column", gap: "0.6rem" }}>
              <select
                aria-label="Assign clinician"
                className="select-field"
                value={assigneeId}
                onChange={(e) => setAssigneeId(e.target.value)}
                required
              >
                <option value="">Select staff member...</option>
                {staff.map((u) => (
                  <option key={u.id} value={u.id}>{u.name} ({u.role})</option>
                ))}
              </select>
              <div style={{ display: "flex", gap: "0.5rem" }}>
                <select
                  aria-label="Assignment role focus"
                  className="select-field"
                  value={roleFocus}
                  onChange={(e) => setRoleFocus(e.target.value as "doctor" | "radiologist" | "nurse")}
                >
                  <option value="doctor">Attending Doctor</option>
                  <option value="radiologist">Radiologist Review</option>
                  <option value="nurse">Care Nurse</option>
                </select>
                <select
                  aria-label="Department"
                  className="select-field"
                  value={deptId}
                  onChange={(e) => setDeptId(e.target.value)}
                >
                  <option value="">Department (Opt)</option>
                  {depts.map((d) => (
                    <option key={d.id} value={d.id}>{d.name}</option>
                  ))}
                </select>
              </div>
              <input
                type="text"
                className="input-field"
                placeholder="Assignment instructions..."
                value={assignNote}
                onChange={(e) => setAssignNote(e.target.value)}
              />
              <button type="submit" className="btn btn-xs btn-navy" disabled={submittingAssign}>
                {submittingAssign ? "Assigning..." : "Assign Specialist"}
              </button>
            </form>
          </SaasCard>
        )}

        {canReview && (
          <SaasCard>
            <h3 style={{ margin: "0 0 0.65rem", fontSize: "0.95rem" }}>Clinical / Radiology Review</h3>
            <form onSubmit={(e) => void handleReview(e)} style={{ display: "flex", flexDirection: "column", gap: "0.6rem" }}>
              <select
                aria-label="Review decision"
                className="select-field"
                value={decision}
                onChange={(e) => setDecision(e.target.value as typeof decision)}
              >
                <option value="under_review">Mark Under Review</option>
                <option value="approved">Approve &amp; Sign Off</option>
                <option value="revision_requested">Request Revision</option>
                <option value="archived">Archive Case</option>
              </select>
              <textarea
                className="textarea-field"
                style={{ minHeight: "64px" }}
                placeholder="Document clinical or imaging review rationale..."
                value={reviewNotes}
                onChange={(e) => setReviewNotes(e.target.value)}
                required
              />
              <button type="submit" className="btn-primary-nav" disabled={submittingReview}>
                {submittingReview ? "Submitting Review..." : "Submit Clinical Review"}
              </button>
            </form>
          </SaasCard>
        )}
      </div>

      <SaasCard>
        <h3 style={{ margin: "0 0 0.7rem", fontSize: "0.95rem" }}>Chronological Case Timeline ({timeline.length})</h3>
        {timeline.length === 0 ? (
          <p className="card-sub">No timeline events recorded yet.</p>
        ) : (
          <div style={{ display: "flex", flexDirection: "column", gap: "0.65rem", borderLeft: "2px solid #cbd5e1", paddingLeft: "1rem", marginLeft: "0.35rem" }}>
            {timeline.map((ev) => (
              <div key={ev.id} style={{ position: "relative" }}>
                <div style={{ fontSize: "0.73rem", color: "#64748b", fontWeight: 600 }}>
                  {new Date(ev.created_at).toLocaleString()} {ev.actor_name ? `• ${ev.actor_name}` : ""}
                </div>
                <div style={{ fontSize: "0.86rem", fontWeight: 700, color: "#0f172a" }}>{ev.title}</div>
                <div style={{ fontSize: "0.81rem", color: "#475569" }}>{ev.description}</div>
              </div>
            ))}
          </div>
        )}
      </SaasCard>
    </div>
  );
}
