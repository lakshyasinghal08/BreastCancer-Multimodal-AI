import { useState, type FormEvent } from "react";
import type { AssistantChatResponse } from "../../types";

interface ChatTurn {
  id: string;
  role: "user" | "assistant";
  content: string;
  supportingEvidence?: string[];
  safetyNotice?: string;
}

interface ChatInterfaceProps {
  reportId: string;
  onAskQuestion: (question: string) => Promise<AssistantChatResponse>;
}

const SUGGESTED_QUESTIONS = [
  "Why was this prediction generated?",
  "Which modality affected the result most?",
  "What happens if MRI is missing?",
  "Why not the opposite prediction?",
  "What additional data would improve confidence?",
];

export function ChatInterface({ reportId, onAskQuestion }: ChatInterfaceProps) {
  const [question, setQuestion] = useState("");
  const [turns, setTurns] = useState<ChatTurn[]>([]);
  const [sending, setSending] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const submitQuestion = async (rawQ: string) => {
    const clean = rawQ.trim();
    if (clean.length < 2 || sending) return;
    setErrorMsg(null);
    const userTurn: ChatTurn = { id: `u-${Date.now()}`, role: "user", content: clean };
    setTurns((prev) => [...prev, userTurn]);
    setQuestion("");
    setSending(true);
    try {
      const resp = await onAskQuestion(clean);
      const aiTurn: ChatTurn = {
        id: `a-${Date.now()}`,
        role: "assistant",
        content: resp.answer,
        supportingEvidence: resp.supporting_evidence,
        safetyNotice: resp.safety_notice,
      };
      setTurns((prev) => [...prev, aiTurn]);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Assistant could not answer right now.");
    } finally {
      setSending(false);
    }
  };

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    void submitQuestion(question);
  };

  return (
    <div className="saas-card" aria-label="Ask AI About This Case">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem", marginBottom: "0.55rem" }}>
        <div>
          <h3 className="card-h" style={{ margin: 0, fontSize: "1rem" }}>
            Ask AI About This Case
          </h3>
          <p className="card-sub" style={{ margin: "0.18rem 0 0" }}>
            Grounded strictly in report {reportId.slice(0, 14)} prediction, XAI weights, SHAP values &amp; MC uncertainty.
          </p>
        </div>
        <span className="status-badge is-created">Zero-Hallucination Grounded Q&amp;A</span>
      </div>

      {/* Quick prompt pills */}
      <div style={{ display: "flex", flexWrap: "wrap", gap: "0.35rem", marginBottom: "0.85rem" }}>
        {SUGGESTED_QUESTIONS.map((sq) => (
          <button
            key={sq}
            type="button"
            className="btn btn-xs"
            disabled={sending}
            onClick={() => void submitQuestion(sq)}
          >
            {sq}
          </button>
        ))}
      </div>

      {/* Conversation thread */}
      <div
        role="log"
        aria-live="polite"
        style={{
          maxHeight: "340px",
          overflowY: "auto",
          display: "grid",
          gap: "0.65rem",
          padding: turns.length ? "0.75rem" : "1rem",
          background: "#f8fafc",
          borderRadius: "10px",
          border: "1px solid #e2e8f0",
          marginBottom: "0.85rem",
        }}
      >
        {turns.length === 0 ? (
          <div style={{ fontSize: "0.82rem", color: "#64748b", textAlign: "center" }}>
            Select a suggested question above or type your own question about modalities, confidence, missing data, or counter-evidence.
          </div>
        ) : (
          turns.map((t) => (
            <div
              key={t.id}
              style={{
                padding: "0.7rem 0.85rem",
                borderRadius: "10px",
                background: t.role === "user" ? "#0f172a" : "#ffffff",
                color: t.role === "user" ? "#ffffff" : "#0f172a",
                border: t.role === "user" ? "none" : "1px solid #cbd5e1",
                justifySelf: t.role === "user" ? "end" : "stretch",
                maxWidth: t.role === "user" ? "85%" : "100%",
              }}
            >
              <div style={{ fontSize: "0.71rem", fontWeight: 700, opacity: 0.78, marginBottom: "0.2rem" }}>
                {t.role === "user" ? "Clinician Question" : "MammoSense AI Assistant"}
              </div>
              <div style={{ fontSize: "0.84rem", lineHeight: 1.5 }}>{t.content}</div>
              {t.supportingEvidence && t.supportingEvidence.length > 0 && (
                <div style={{ display: "flex", flexWrap: "wrap", gap: "0.28rem", marginTop: "0.45rem" }}>
                  {t.supportingEvidence.map((ev) => (
                    <span
                      key={ev}
                      style={{
                        fontSize: "0.72rem",
                        background: "#f1f5f9",
                        color: "#334155",
                        padding: "0.14rem 0.45rem",
                        borderRadius: "6px",
                      }}
                    >
                      {ev}
                    </span>
                  ))}
                </div>
              )}
              {t.safetyNotice && (
                <div style={{ fontSize: "0.71rem", color: "#64748b", marginTop: "0.45rem", fontStyle: "italic" }}>
                  {t.safetyNotice}
                </div>
              )}
            </div>
          ))
        )}
        {sending && (
          <div style={{ fontSize: "0.8rem", color: "#475569", display: "flex", alignItems: "center", gap: "0.45rem" }}>
            <span className="spinner" aria-hidden="true" />
            <span>Synthesizing evidence-grounded response...</span>
          </div>
        )}
      </div>

      {errorMsg && (
        <div
          role="alert"
          style={{
            marginBottom: "0.65rem",
            padding: "0.55rem 0.75rem",
            background: "#fff1f2",
            border: "1px solid #fecdd3",
            borderRadius: "8px",
            color: "#9f1239",
            fontSize: "0.8rem",
          }}
        >
          {errorMsg}
        </div>
      )}

      <form onSubmit={handleSubmit} style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap" }}>
        <input
          type="text"
          className="input-field"
          style={{ flex: "1 1 260px", marginBottom: 0 }}
          placeholder="Ask about dominant modality, missing data impact, confidence, or why not opposite class..."
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          disabled={sending}
          aria-label="Ask AI clinical assistant a question about this case"
        />
        <button
          type="submit"
          className="btn btn-navy"
          disabled={sending || question.trim().length < 2}
        >
          {sending ? "Asking..." : "Ask AI →"}
        </button>
      </form>
    </div>
  );
}
