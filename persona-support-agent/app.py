"""
app.py — Streamlit Web Interface for the Persona-Adaptive Customer Support Agent

LAYOUT:
  Left sidebar  → System status, knowledge base stats, escalation controls
  Main area     → Chat interface (messages + responses)
  Below message → Expandable panels: Persona info, Retrieved Sources, Escalation details

STARTUP FLOW:
  1. App loads → RAGPipeline initialises → documents ingested (if not already in DB)
  2. User types a message → classify persona → retrieve docs → check escalation → generate response
  3. Full result displayed with all metadata visible

STREAMLIT SESSION STATE:
  Streamlit re-runs the entire script on every user interaction.
  We use st.session_state to persist objects (like the pipeline) and the chat history
  across re-runs so the conversation continues correctly.
"""

import json
import logging
import streamlit as st

# Configure logging before importing our modules
logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")

from src.rag_pipeline import RAGPipeline
from src.classifier import classify_persona
from src.generator import generate_response
from src.escalator import should_escalate, generate_handoff_summary
from src.config import CONFIDENCE_THRESHOLD

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG — must be the first Streamlit call
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="AI Support Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
/* ── General page style ── */
.main .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

/* ── Chat message bubbles ── */
.user-bubble {
    background: #1e3a5f;
    color: #ffffff;
    border-radius: 18px 18px 4px 18px;
    padding: 12px 18px;
    margin: 8px 0 8px 15%;
    font-size: 0.95rem;
    line-height: 1.5;
}
.assistant-bubble {
    background: #f0f4ff;
    color: #1a1a2e;
    border-radius: 18px 18px 18px 4px;
    padding: 12px 18px;
    margin: 8px 15% 8px 0;
    font-size: 0.95rem;
    line-height: 1.5;
    border-left: 4px solid #4a6fa5;
}
.escalated-bubble {
    background: #fff4e6;
    color: #7c3d00;
    border-radius: 18px 18px 18px 4px;
    padding: 12px 18px;
    margin: 8px 15% 8px 0;
    font-size: 0.95rem;
    line-height: 1.5;
    border-left: 4px solid #f0a500;
}

/* ── Persona badges ── */
.persona-badge {
    display: inline-block;
    padding: 4px 12px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.5px;
    text-transform: uppercase;
    margin-bottom: 8px;
}
.badge-tech    { background: #dbeafe; color: #1e40af; }
.badge-frust   { background: #fee2e2; color: #991b1b; }
.badge-exec    { background: #d1fae5; color: #065f46; }
.badge-unknown { background: #f3f4f6; color: #374151; }

/* ── Status indicators ── */
.status-ok      { color: #16a34a; font-weight: 600; }
.status-warn    { color: #d97706; font-weight: 600; }
.status-error   { color: #dc2626; font-weight: 600; }

/* ── Escalation notice ── */
.escalation-box {
    background: linear-gradient(135deg, #fff7ed, #ffedd5);
    border: 2px solid #fb923c;
    border-radius: 12px;
    padding: 14px 18px;
    margin: 8px 0;
}
.escalation-box h4 { color: #9a3412; margin: 0 0 6px 0; }

/* ── Source chip ── */
.source-chip {
    display: inline-block;
    background: #e0e7ff;
    color: #3730a3;
    border-radius: 12px;
    padding: 3px 10px;
    margin: 3px;
    font-size: 0.78rem;
    font-weight: 600;
}

/* ── Score bar ── */
.score-bar-wrap { background: #e5e7eb; border-radius: 4px; height: 6px; margin: 3px 0 10px; }
.score-bar-fill { background: #4a6fa5; height: 6px; border-radius: 4px; }

/* ── Header ── */
.app-header {
    background: linear-gradient(135deg, #1e3a5f, #2d5986);
    color: white;
    padding: 20px 28px;
    border-radius: 14px;
    margin-bottom: 24px;
}
.app-header h1 { margin: 0; font-size: 1.6rem; }
.app-header p  { margin: 6px 0 0; opacity: 0.85; font-size: 0.9rem; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE INITIALISATION
# ─────────────────────────────────────────────────────────────────────────────

def init_session_state():
    """Set up all session state keys that don't exist yet."""
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = None
    if "pipeline_ready" not in st.session_state:
        st.session_state.pipeline_ready = False
    if "messages" not in st.session_state:
        # Each message: {role, content, metadata}
        # metadata holds persona, chunks, escalation info for display
        st.session_state.messages = []
    if "total_queries" not in st.session_state:
        st.session_state.total_queries = 0
    if "total_escalations" not in st.session_state:
        st.session_state.total_escalations = 0


init_session_state()


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE INITIALISATION (cached so it runs only once per session)
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner=False)
def load_pipeline() -> RAGPipeline:
    """
    @st.cache_resource means Streamlit keeps this object alive across reruns.
    Without this, we'd re-ingest all documents on every user message — very slow.
    """
    pipeline = RAGPipeline()
    pipeline.ingest_all_documents()
    return pipeline


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ System Panel")
    st.divider()

    # ── Initialise pipeline ──────────────────────────────────────────────────
    if not st.session_state.pipeline_ready:
        with st.spinner("Loading knowledge base..."):
            try:
                st.session_state.pipeline = load_pipeline()
                st.session_state.pipeline_ready = True
            except Exception as e:
                st.error(f"Failed to load pipeline: {e}")

    # ── Status display ───────────────────────────────────────────────────────
    if st.session_state.pipeline_ready and st.session_state.pipeline:
        stats = st.session_state.pipeline.get_collection_stats()
        st.markdown(f"<span class='status-ok'>● Knowledge Base Ready</span>", unsafe_allow_html=True)
        st.caption(f"{stats['total_chunks']} chunks indexed")
    else:
        st.markdown("<span class='status-error'>● Knowledge Base Not Ready</span>", unsafe_allow_html=True)

    st.divider()

    # ── Session stats ────────────────────────────────────────────────────────
    st.markdown("### 📊 Session Stats")
    col_a, col_b = st.columns(2)
    col_a.metric("Queries", st.session_state.total_queries)
    col_b.metric("Escalations", st.session_state.total_escalations)

    st.divider()

    # ── Configuration display ────────────────────────────────────────────────
    st.markdown("### 🔧 Configuration")
    st.caption(f"Confidence threshold: `{CONFIDENCE_THRESHOLD}`")
    st.caption("Top-K retrieval: `4`")
    st.caption("Chunk size: `500` chars")
    st.caption("Model: `gemini-2.5-flash`")
    st.caption("Embeddings: `text-embedding-004`")
    st.caption("Vector DB: `ChromaDB`")

    st.divider()

    # ── Persona legend ───────────────────────────────────────────────────────
    st.markdown("### 🎭 Personas")
    st.markdown("<span class='persona-badge badge-tech'>🔧 Technical Expert</span> Developer / Engineer", unsafe_allow_html=True)
    st.markdown("<span class='persona-badge badge-frust'>😤 Frustrated User</span> Upset / Struggling", unsafe_allow_html=True)
    st.markdown("<span class='persona-badge badge-exec'>💼 Business Executive</span> Outcome-focused", unsafe_allow_html=True)

    st.divider()

    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.total_queries = 0
        st.session_state.total_escalations = 0
        st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN AREA — HEADER
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="app-header">
    <h1>🤖 Persona-Adaptive Customer Support Agent</h1>
    <p>Powered by Gemini · ChromaDB · LangChain · RAG · Human Escalation</p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HELPER FUNCTIONS FOR RENDERING
# ─────────────────────────────────────────────────────────────────────────────

def get_badge_html(persona: str) -> str:
    mapping = {
        "Technical Expert":  ("badge-tech",  "🔧 Technical Expert"),
        "Frustrated User":   ("badge-frust", "😤 Frustrated User"),
        "Business Executive":("badge-exec",  "💼 Business Executive"),
    }
    cls, label = mapping.get(persona, ("badge-unknown", persona))
    return f"<span class='persona-badge {cls}'>{label}</span>"


def render_message(msg: dict):
    """Render a single message with its metadata panels."""
    role = msg["role"]
    content = msg["content"]
    metadata = msg.get("metadata", {})

    if role == "user":
        st.markdown(f"<div class='user-bubble'>{content}</div>", unsafe_allow_html=True)
        return

    # ── Assistant message ──────────────────────────────────────────────────
    escalated = metadata.get("escalated", False)
    bubble_cls = "escalated-bubble" if escalated else "assistant-bubble"
    st.markdown(f"<div class='{bubble_cls}'>{content}</div>", unsafe_allow_html=True)

    # ── Metadata row below the bubble ─────────────────────────────────────
    if metadata:
        persona = metadata.get("persona", "")
        persona_conf = metadata.get("persona_confidence", 0.0)
        chunks = metadata.get("chunks", [])
        handoff = metadata.get("handoff", None)

        # Three expander columns
        col1, col2, col3 = st.columns([1, 1.5, 1.5])

        # -- Persona panel --
        with col1:
            with st.expander("🎭 Persona Detected", expanded=False):
                st.markdown(get_badge_html(persona), unsafe_allow_html=True)
                st.caption(f"Confidence: {persona_conf:.0%}")
                reasoning = metadata.get("persona_reasoning", "")
                if reasoning:
                    st.caption(f"_{reasoning}_")

        # -- Sources panel --
        with col2:
            with st.expander(f"📄 Retrieved Sources ({len(chunks)})", expanded=False):
                if chunks:
                    for chunk in chunks:
                        src = chunk.get("source", "unknown")
                        score = chunk.get("score", 0.0)
                        text_preview = chunk.get("text", "")[:120] + "..."
                        st.markdown(f"<span class='source-chip'>📁 {src}</span>", unsafe_allow_html=True)
                        st.caption(f"Relevance: {score:.2%}")
                        # Score bar
                        fill_pct = int(score * 100)
                        st.markdown(
                            f"<div class='score-bar-wrap'>"
                            f"<div class='score-bar-fill' style='width:{fill_pct}%'></div>"
                            f"</div>",
                            unsafe_allow_html=True
                        )
                        st.caption(text_preview)
                        st.divider()
                else:
                    st.caption("No documents retrieved.")

        # -- Escalation panel --
        with col3:
            with st.expander("🚨 Escalation Status", expanded=False):
                if escalated:
                    st.markdown("""
                    <div class='escalation-box'>
                        <h4>⚠️ Escalated to Human Agent</h4>
                    </div>
                    """, unsafe_allow_html=True)
                    st.caption(metadata.get("escalation_reason", ""))
                    if handoff:
                        st.markdown("**Handoff Summary:**")
                        st.json(handoff)
                else:
                    st.markdown("<span class='status-ok'>✅ Handled by AI Agent</span>", unsafe_allow_html=True)
                    if chunks:
                        best = max(c["score"] for c in chunks)
                        st.caption(f"Best retrieval score: {best:.2%}")


# ─────────────────────────────────────────────────────────────────────────────
# DISPLAY EXISTING CHAT HISTORY
# ─────────────────────────────────────────────────────────────────────────────

# Introductory placeholder if chat is empty
if not st.session_state.messages:
    st.markdown("""
    <div style='text-align:center; padding: 40px 20px; color: #6b7280;'>
        <div style='font-size: 3rem;'>💬</div>
        <p style='font-size: 1.1rem; font-weight: 600; color: #374151;'>
            How can I help you today?
        </p>
        <p style='font-size: 0.9rem;'>
            Ask about billing, account access, API issues, or anything else.<br>
            The agent will detect your persona and adapt its response style automatically.
        </p>
        <br>
        <p style='font-size: 0.85rem; color: #9ca3af;'>
            <strong>Try:</strong> "My API key returns 401 errors" · "I've been charged twice!" · 
            "What's the SLA for P1 incidents?"
        </p>
    </div>
    """, unsafe_allow_html=True)
else:
    for msg in st.session_state.messages:
        render_message(msg)


# ─────────────────────────────────────────────────────────────────────────────
# CHAT INPUT AND PROCESSING
# ─────────────────────────────────────────────────────────────────────────────

user_input = st.chat_input("Type your support question here...")

if user_input and st.session_state.pipeline_ready:
    # -- Store user message --
    st.session_state.messages.append({
        "role": "user",
        "content": user_input,
        "metadata": {}
    })
    st.session_state.total_queries += 1

    # -- Process the query --
    with st.spinner("Thinking..."):

        # 1. Classify persona
        classification = classify_persona(user_input)
        persona = classification["persona"]
        persona_confidence = classification["confidence"]
        persona_reasoning = classification["reasoning"]

        # 2. Retrieve relevant documents
        pipeline: RAGPipeline = st.session_state.pipeline
        chunks = pipeline.retrieve(user_input)

        # 3. Build conversation history for escalation context
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[:-1]  # exclude the current user message
        ]

        # 4. Check for escalation
        escalate, escalation_reason = should_escalate(user_input, chunks, history)

        # 5. Generate response or escalation message
        if escalate:
            st.session_state.total_escalations += 1
            handoff = generate_handoff_summary(
                user_query=user_input,
                persona=persona,
                persona_confidence=persona_confidence,
                context_chunks=chunks,
                escalation_reason=escalation_reason,
                conversation_history=history,
            )
            response_text = (
                "I understand the importance of your request and want to make sure "
                "you receive the best possible assistance. I'm connecting you with "
                "a human support specialist who has the expertise to resolve this for you. "
                "A handoff summary has been generated below — your specialist will have "
                "full context and you won't need to repeat yourself. 🤝"
            )
        else:
            handoff = None
            response_text = generate_response(
                user_query=user_input,
                persona=persona,
                context_chunks=chunks,
            )

    # -- Store assistant response with all metadata --
    assistant_msg = {
        "role": "assistant",
        "content": response_text,
        "metadata": {
            "persona": persona,
            "persona_confidence": persona_confidence,
            "persona_reasoning": persona_reasoning,
            "chunks": chunks,
            "escalated": escalate,
            "escalation_reason": escalation_reason if escalate else "",
            "handoff": handoff,
        }
    }
    st.session_state.messages.append(assistant_msg)

    # -- Rerun to refresh the UI with the new messages --
    st.rerun()

elif user_input and not st.session_state.pipeline_ready:
    st.error("Knowledge base is still loading. Please wait a moment and try again.")
