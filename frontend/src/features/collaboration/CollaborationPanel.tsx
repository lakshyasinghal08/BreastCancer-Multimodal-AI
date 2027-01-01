import { useCallback, useEffect, useState, type FormEvent } from "react";
import { SaasCard, StatusBadge } from "../../components/ui";
import { useAuth } from "../../hooks/useAuth";
import { useToast } from "../../hooks/useToast";
import { addCaseComment, addCaseNote, fetchCaseComments, fetchCaseNotes } from "../../services/api";
import type { CaseCommentItem, ClinicalNoteItem } from "../../types";

export function CollaborationPanel({ caseId }: { caseId: string }) {
  const { user } = useAuth();
  const { showToast } = useToast();
  const [notes, setNotes] = useState<ClinicalNoteItem[]>([]);
  const [comments, setComments] = useState<CaseCommentItem[]>([]);

  const [noteType, setNoteType] = useState<"clinical" | "radiology" | "research" | "review">("clinical");
  const [noteVisibility, setNoteVisibility] = useState<"organization" | "department" | "private">("organization");
  const [noteContent, setNoteContent] = useState("");
  const [savingNote, setSavingNote] = useState(false);

  const [commentText, setCommentText] = useState("");
  const [mentionText, setMentionText] = useState("");
  const [postingComment, setPostingComment] = useState(false);

  const load = useCallback(async () => {
    try {
      const [nRows, cRows] = await Promise.all([fetchCaseNotes(caseId), fetchCaseComments(caseId)]);
      setNotes(nRows);
      setComments(cRows);
    } catch {
      // Non-fatal fallback
    }
  }, [caseId]);

  useEffect(() => {
    void load();
  }, [load]);

  const canNote = Boolean(user?.permissions?.includes("ADD_NOTES") || user?.role !== "demo_user");
  const canComment = Boolean(user?.permissions?.includes("ADD_COMMENTS") || user?.role !== "demo_user");

  const handleAddNote = async (e: FormEvent) => {
    e.preventDefault();
    if (noteContent.trim().length < 2) return;
    setSavingNote(true);
    try {
      await addCaseNote(caseId, {
        note_type: noteType,
        visibility: noteVisibility,
        content: noteContent.trim(),
      });
      setNoteContent("");
      await load();
      showToast("Structured clinical note saved.", "success");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Failed to add clinical note.", "error");
    } finally {
      setSavingNote(false);
    }
  };

  const handleAddComment = async (e: FormEvent) => {
    e.preventDefault();
    if (!commentText.trim()) return;
    setPostingComment(true);
    try {
      const mentions = mentionText
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      await addCaseComment(caseId, {
        content: commentText.trim(),
        mentions,
        is_internal: true,
      });
      setCommentText("");
      setMentionText("");
      await load();
      showToast("Posted organization-private comment.", "success");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Failed to post comment.", "error");
    } finally {
      setPostingComment(false);
    }
  };

  return (
    <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(300px, 1fr))", gap: "1rem", marginTop: "1rem" }}>
      {/* Structured Clinical Notes */}
      <SaasCard>
        <h3 style={{ margin: "0 0 0.65rem", fontSize: "0.96rem" }}>Structured Clinical Notes ({notes.length})</h3>
        {canNote && (
          <form onSubmit={(e) => void handleAddNote(e)} style={{ display: "flex", flexDirection: "column", gap: "0.5rem", marginBottom: "0.9rem" }}>
            <div style={{ display: "flex", gap: "0.5rem" }}>
              <select
                aria-label="Note type"
                className="select-field"
                value={noteType}
                onChange={(e) => setNoteType(e.target.value as typeof noteType)}
              >
                <option value="clinical">Clinical Note</option>
                <option value="radiology">Radiology Note</option>
                <option value="research">Research Note</option>
                <option value="review">Review Note</option>
              </select>
              <select
                aria-label="Note visibility"
                className="select-field"
                value={noteVisibility}
                onChange={(e) => setNoteVisibility(e.target.value as typeof noteVisibility)}
              >
                <option value="organization">Organization</option>
                <option value="department">Department Only</option>
                <option value="private">Private</option>
              </select>
            </div>
            <textarea
              className="textarea-field"
              style={{ minHeight: "62px" }}
              placeholder="Write structured observation or pathology correlation..."
              value={noteContent}
              onChange={(e) => setNoteContent(e.target.value)}
              required
            />
            <button type="submit" className="btn btn-xs btn-navy" disabled={savingNote}>
              {savingNote ? "Saving Note..." : "Add Structured Note"}
            </button>
          </form>
        )}

        <div style={{ display: "flex", flexDirection: "column", gap: "0.55rem", maxHeight: "260px", overflowY: "auto" }}>
          {notes.length === 0 ? (
            <p className="card-sub" style={{ margin: 0 }}>No clinical notes recorded yet.</p>
          ) : (
            notes.map((n) => (
              <div key={n.id} style={{ padding: "0.65rem", borderRadius: "8px", border: "1px solid #e2e8f0", background: "#f8fafc" }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: "0.73rem", marginBottom: "0.25rem" }}>
                  <span><strong>{n.author_name}</strong> ({n.author_role}) &bull; v{n.version}</span>
                  <StatusBadge tone="info">{n.note_type} / {n.visibility}</StatusBadge>
                </div>
                <div style={{ fontSize: "0.82rem", color: "#1e293b", whiteSpace: "pre-wrap" }}>{n.content}</div>
              </div>
            ))
          )}
        </div>
      </SaasCard>

      {/* Organization-Private Collaboration Discussion */}
      <SaasCard>
        <h3 style={{ margin: "0 0 0.65rem", fontSize: "0.96rem" }}>Clinician Collaboration Thread ({comments.length})</h3>
        <div style={{ display: "flex", flexDirection: "column", gap: "0.55rem", maxHeight: "240px", overflowY: "auto", marginBottom: "0.85rem" }}>
          {comments.length === 0 ? (
            <p className="card-sub" style={{ margin: 0 }}>No discussion comments yet. Start an organization-private thread below.</p>
          ) : (
            comments.map((cm) => (
              <div key={cm.id} style={{ padding: "0.65rem", borderRadius: "8px", border: "1px solid #e2e8f0", background: "#ffffff" }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.73rem", color: "#64748b", marginBottom: "0.2rem" }}>
                  <span><strong style={{ color: "#0f172a" }}>{cm.author_name}</strong> ({cm.author_role})</span>
                  <span>{new Date(cm.created_at).toLocaleTimeString()}</span>
                </div>
                <div style={{ fontSize: "0.83rem", color: "#1e293b" }}>{cm.content}</div>
                {cm.mentions.length > 0 && (
                  <div style={{ fontSize: "0.72rem", color: "#2563eb", marginTop: "0.2rem" }}>
                    Mentions: {cm.mentions.join(", ")}
                  </div>
                )}
              </div>
            ))
          )}
        </div>

        {canComment && (
          <form onSubmit={(e) => void handleAddComment(e)} style={{ display: "flex", flexDirection: "column", gap: "0.45rem" }}>
            <input
              type="text"
              className="input-field"
              placeholder='Comment (e.g., "Please review MRI findings")'
              value={commentText}
              onChange={(e) => setCommentText(e.target.value)}
              required
            />
            <input
              type="text"
              className="input-field"
              placeholder="Optional @mentions (comma-separated emails or names)"
              value={mentionText}
              onChange={(e) => setMentionText(e.target.value)}
            />
            <button type="submit" className="btn-primary-nav" disabled={postingComment}>
              {postingComment ? "Posting..." : "Post Organization-Private Comment"}
            </button>
          </form>
        )}
      </SaasCard>
    </div>
  );
}
