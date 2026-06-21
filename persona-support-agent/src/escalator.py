"""
escalator.py — Escalation Detection and Human Handoff Generator

WHAT THIS FILE DOES:
  Decides whether a conversation should be escalated to a human support agent,
  and if so, generates a structured JSON handoff summary for the human to act on.

WHEN TO ESCALATE:
  1. LOW CONFIDENCE: The best retrieved document chunk has a confidence score
     below CONFIDENCE_THRESHOLD (default 0.45). This means our knowledge base
     doesn't have a good answer — making something up would be worse than escalating.

  2. SENSITIVE TOPICS: Some topics (billing disputes, refunds, legal, fraud) should
     always go to a human regardless of retrieval quality. An AI confidently giving
     wrong advice on "can I get a refund?" is more dangerous than not answering.

  3. NO DOCUMENTS FOUND: If the vector database returned zero chunks, we have
     absolutely no grounding for a response.

WHY GENERATE A STRUCTURED HANDOFF JSON?
  When a human agent receives an escalated ticket, they need context immediately:
  - Who is the customer and what do they want? (persona + issue summary)
  - What does the AI already know about this? (retrieved documents)
  - What was already tried? (for multi-turn conversations)
  - What should the human do first? (recommended next steps)
  
  A well-structured handoff reduces average handle time and prevents the customer
  from repeating themselves to the human agent.
"""

import json
import logging
from datetime import datetime, timezone

from src.config import CONFIDENCE_THRESHOLD, SENSITIVE_TOPICS

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# ESCALATION DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def should_escalate(
    user_query: str,
    context_chunks: list[dict],
    conversation_history: list[dict] | None = None,
) -> tuple[bool, str]:
    """
    Determine whether this query should be escalated to a human agent.

    Args:
        user_query:           The user's current message
        context_chunks:       Retrieved document chunks from the RAG pipeline
        conversation_history: Optional list of prior conversation turns

    Returns:
        A tuple of (should_escalate: bool, reason: str)
        - should_escalate: True if we should hand off to human
        - reason:          Human-readable explanation of why escalation was triggered
    """

    # ── Check 1: No documents retrieved ──────────────────────────────────────
    if not context_chunks:
        reason = "No relevant documents found in the knowledge base for this query."
        logger.info(f"Escalation triggered: {reason}")
        return True, reason

    # ── Check 2: Low retrieval confidence ────────────────────────────────────
    # Get the best (highest) confidence score from retrieved chunks
    best_score = max(chunk.get("score", 0.0) for chunk in context_chunks)

    if best_score < CONFIDENCE_THRESHOLD:
        reason = (
            f"Retrieval confidence ({best_score:.2f}) is below the threshold "
            f"({CONFIDENCE_THRESHOLD}). The knowledge base may not contain "
            "sufficient information to answer this accurately."
        )
        logger.info(f"Escalation triggered: {reason}")
        return True, reason

    # ── Check 3: Sensitive topic detection ───────────────────────────────────
    # Check both the query text and any conversation history for sensitive keywords
    full_text = user_query.lower()
    if conversation_history:
        for turn in conversation_history:
            full_text += " " + turn.get("content", "").lower()

    for topic in SENSITIVE_TOPICS:
        if topic.lower() in full_text:
            reason = (
                f"Sensitive topic detected: '{topic}'. "
                "This issue requires human review to ensure accurate resolution "
                "and compliance with our policies."
            )
            logger.info(f"Escalation triggered: {reason}")
            return True, reason

    # ── No escalation needed ──────────────────────────────────────────────────
    return False, ""


# ─────────────────────────────────────────────────────────────────────────────
# HANDOFF SUMMARY GENERATOR
# ─────────────────────────────────────────────────────────────────────────────

def generate_handoff_summary(
    user_query: str,
    persona: str,
    persona_confidence: float,
    context_chunks: list[dict],
    escalation_reason: str,
    conversation_history: list[dict] | None = None,
) -> dict:
    """
    Generate a structured JSON summary for the human support agent.

    This summary is designed to give the agent everything they need to
    pick up the conversation without asking the customer to repeat themselves.

    Args:
        user_query:           The user's current message
        persona:              Detected persona ("Technical Expert", etc.)
        persona_confidence:   How confident the classifier was (0.0–1.0)
        context_chunks:       Retrieved chunks (may be empty if no docs found)
        escalation_reason:    Why escalation was triggered (from should_escalate)
        conversation_history: Prior conversation turns [{role, content}]

    Returns:
        A dict structured as the assignment's required handoff JSON format.
        This can be json.dumps()'d and displayed or sent to a ticketing system.
    """

    # Deduplicate the list of source documents used
    sources_used = list({chunk["source"] for chunk in context_chunks}) if context_chunks else []

    # Build a concise issue summary (first 200 chars of the user query + persona context)
    issue_summary = user_query.strip()
    if len(issue_summary) > 200:
        issue_summary = issue_summary[:200] + "..."

    # Determine recommended next steps based on persona and escalation reason
    next_steps = _recommend_next_steps(persona, escalation_reason, sources_used)

    # Format conversation history for the handoff
    history_for_handoff = []
    if conversation_history:
        for turn in conversation_history[-6:]:  # last 6 turns max, to keep it concise
            history_for_handoff.append({
                "role": turn.get("role", "unknown"),
                "message": turn.get("content", "")[:300],  # truncate long turns
            })

    # What has the AI already attempted?
    actions_attempted = ["Persona classification", "Knowledge base search (RAG retrieval)"]
    if context_chunks:
        actions_attempted.append(
            f"Retrieved {len(context_chunks)} relevant document chunk(s) — "
            f"best relevance score: {max(c['score'] for c in context_chunks):.2f}"
        )
    else:
        actions_attempted.append("No relevant documents found in knowledge base")

    handoff = {
        "escalation_timestamp": datetime.now(timezone.utc).isoformat(),
        "escalation_reason": escalation_reason,
        "persona": persona,
        "persona_detection_confidence": round(persona_confidence, 2),
        "issue_summary": issue_summary,
        "conversation_history": history_for_handoff,
        "documents_used": sources_used,
        "retrieval_scores": [
            {"source": c["source"], "score": round(c["score"], 3)}
            for c in context_chunks
        ] if context_chunks else [],
        "actions_attempted": actions_attempted,
        "recommended_next_steps": next_steps,
        "priority": _determine_priority(escalation_reason, persona),
    }

    logger.info(f"Generated handoff summary for persona '{persona}'. Priority: {handoff['priority']}")
    return handoff


def _recommend_next_steps(persona: str, escalation_reason: str, sources: list[str]) -> str:
    """
    Generate a context-aware recommendation for the human agent.
    This is a simple rule-based system — for production you'd use another LLM call.
    """
    reason_lower = escalation_reason.lower()

    if "billing" in reason_lower or "refund" in reason_lower or "charge" in reason_lower:
        return (
            "1. Verify the customer's account and payment history in the billing dashboard. "
            "2. Review recent transactions for the disputed charge. "
            "3. Apply refund or credit per the 14-day refund policy if eligible. "
            "4. If outside the 14-day window, escalate to billing manager for discretionary review."
        )
    elif "legal" in reason_lower or "lawsuit" in reason_lower:
        return (
            "1. Do not make any admissions or commitments on behalf of the company. "
            "2. Collect all relevant account and conversation records. "
            "3. Route immediately to the Legal department. "
            "4. Acknowledge receipt to the customer with a case reference number."
        )
    elif "fraud" in reason_lower or "unauthorized" in reason_lower:
        return (
            "1. Immediately suspend the affected account to prevent further unauthorized access. "
            "2. Initiate account security review with the Security team. "
            "3. Contact the customer on a verified channel to confirm their identity. "
            "4. Review audit logs for the past 30 days for suspicious activity."
        )
    elif "no relevant documents" in reason_lower or "knowledge base" in reason_lower:
        return (
            "1. This query falls outside the current knowledge base — no AI answer was provided. "
            "2. Resolve manually and consider adding this topic to the knowledge base. "
            "3. Assign to the appropriate specialist team based on the issue category."
        )
    elif "confidence" in reason_lower:
        return (
            "1. The AI found potentially relevant documents but with low confidence. "
            f"   Documents found: {', '.join(sources) if sources else 'none'}. "
            "2. Review those documents and verify if they apply to the customer's issue. "
            "3. If they do apply, respond manually using the document content as reference."
        )
    else:
        return (
            "1. Review the customer's account history and recent activity. "
            "2. Identify the root cause using available diagnostic tools. "
            "3. Apply the appropriate resolution from our internal runbooks. "
            "4. Follow up with the customer within the SLA response window."
        )


def _determine_priority(escalation_reason: str, persona: str) -> str:
    """
    Map escalation reason and persona to a ticket priority level.
    P1 = Critical, P2 = High, P3 = Normal
    """
    reason_lower = escalation_reason.lower()

    # Highest priority: security or legal issues
    if any(word in reason_lower for word in ["fraud", "legal", "lawsuit", "breach", "unauthorized"]):
        return "P1 - Critical"

    # High priority: billing disputes or business executive (SLA sensitivity)
    if any(word in reason_lower for word in ["billing", "refund", "chargeback"]):
        return "P2 - High"

    if persona == "Business Executive":
        return "P2 - High"

    # Normal priority: everything else
    return "P3 - Normal"


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    # Test escalation detection
    query_billing = "I was charged twice this month and I demand a full refund immediately!"
    chunks_low_score = [{"source": "faq.md", "score": 0.31, "text": "Some vaguely related content."}]

    escalate, reason = should_escalate(query_billing, chunks_low_score)
    print(f"Should escalate: {escalate}")
    print(f"Reason: {reason}")

    # Test handoff summary generation
    handoff = generate_handoff_summary(
        user_query=query_billing,
        persona="Frustrated User",
        persona_confidence=0.91,
        context_chunks=chunks_low_score,
        escalation_reason=reason,
        conversation_history=[
            {"role": "user", "content": "I can't believe this happened."},
            {"role": "assistant", "content": "I understand your concern..."},
        ]
    )

    print("\n" + "="*60)
    print("HANDOFF SUMMARY:")
    print("="*60)
    print(json.dumps(handoff, indent=2))
