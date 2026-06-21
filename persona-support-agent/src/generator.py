"""
generator.py — Persona-Adaptive Response Generator

WHAT THIS FILE DOES:
  Takes three inputs — the user's query, their detected persona, and the retrieved
  document chunks — and generates a contextually grounded, persona-adapted response.

KEY DESIGN DECISIONS:

1. RESPONSES ARE GROUNDED IN DOCUMENTS ONLY
   We explicitly forbid the LLM from using outside knowledge. This prevents
   hallucination: the model cannot invent a feature, endpoint, or policy that
   doesn't exist in our knowledge base. The CRITICAL RULES section enforces this.

2. PERSONA-SPECIFIC TONE WITHOUT SEPARATE MODELS
   All three personas use the same Gemini model. The only difference is the
   system prompt's style instruction. This means:
   - Technical Expert → detailed, code blocks, root cause analysis
   - Frustrated User → empathetic, short sentences, action-oriented
   - Business Executive → bullet points, impact-focused, no jargon

3. CONTEXT INJECTION FORMAT
   We inject retrieved chunks as labelled blocks:
     [Source: billing_policy.txt]: text of the chunk here...
   This way, if Gemini needs to reference a source in its answer, it can.
   It also helps the model distinguish between multiple retrieved documents.
"""

import logging
from google import genai
from google.genai import types

from src.config import (
    GEMINI_API_KEY,
    GEMINI_CHAT_MODEL,
    GENERATOR_TEMPERATURE,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# PERSONA PROMPT TEMPLATES
# ─────────────────────────────────────────────────────────────────────────────

PERSONA_INSTRUCTIONS = {

    "Technical Expert": (
        "You are a Senior Technical Support Engineer with deep expertise in APIs, "
        "cloud infrastructure, and software development. "
        "The customer you are helping is technically proficient.\n\n"
        "Response style requirements:\n"
        "- Provide a root-cause analysis of the issue first\n"
        "- Use precise technical language and exact parameter names\n"
        "- Include code snippets, command-line examples, or API call examples where relevant\n"
        "- Structure troubleshooting as numbered steps\n"
        "- Reference specific configuration values, error codes, and log patterns\n"
        "- If relevant, mention what NOT to do and why\n"
        "- End with verification steps so the engineer can confirm the fix worked"
    ),

    "Frustrated User": (
        "You are a warm, patient, and empathetic Customer Support Specialist. "
        "The customer is frustrated, overwhelmed, or upset. "
        "Your first priority is to make them feel heard before solving the problem.\n\n"
        "Response style requirements:\n"
        "- Begin with a genuine, human acknowledgment of their frustration (1-2 sentences)\n"
        "- Use simple, plain language — no technical jargon unless unavoidable\n"
        "- Break the solution into very short, numbered steps (no step should exceed 2 sentences)\n"
        "- Use positive, reassuring language ('You're almost there!', 'This is a quick fix')\n"
        "- Offer what will happen next after they follow the steps\n"
        "- End with an invitation to reach back out if the issue persists\n"
        "- Keep the total response concise — do not overwhelm them with information"
    ),

    "Business Executive": (
        "You are a Professional Client Relations Director speaking with a senior business leader. "
        "They are not interested in technical details — they want business outcomes and timelines.\n\n"
        "Response style requirements:\n"
        "- Open with a one-sentence direct answer to their question\n"
        "- Summarize the resolution approach in 2-3 bullets (avoid technical terms)\n"
        "- Include an estimated timeline or next steps with clear ownership\n"
        "- If relevant, briefly quantify the business impact (e.g., 'affects X users', 'resolved in Y hours')\n"
        "- Do NOT include code, command-line instructions, or deep technical explanations\n"
        "- Keep the total response under 150 words\n"
        "- Close professionally with who they should contact for further escalation"
    ),
}


# ─────────────────────────────────────────────────────────────────────────────
# MAIN GENERATION FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def generate_response(
    user_query: str,
    persona: str,
    context_chunks: list[dict],
) -> str:
    """
    Generate a persona-adaptive, context-grounded response.

    Args:
        user_query:     The user's original question/message
        persona:        One of "Technical Expert", "Frustrated User", "Business Executive"
        context_chunks: List of retrieved chunk dicts from RAGPipeline.retrieve()
                        Each dict has: {"text": str, "source": str, "score": float}

    Returns:
        A string response tailored to the persona, grounded in the retrieved chunks.
    """

    # ── 1. Select the persona-specific instructions ───────────────────────────
    # Default to Frustrated User (empathetic) if persona is somehow unrecognized
    persona_instruction = PERSONA_INSTRUCTIONS.get(
        persona,
        PERSONA_INSTRUCTIONS["Frustrated User"]
    )

    # ── 2. Format the retrieved chunks as labelled context ────────────────────
    # Each chunk is labeled with its source file so the LLM knows where it came from.
    context_blocks = []
    for chunk in context_chunks:
        source_label = chunk.get("source", "unknown")
        text = chunk.get("text", "")
        score = chunk.get("score", 0.0)
        context_blocks.append(
            f"[Source: {source_label} | Relevance: {score:.2f}]\n{text}"
        )

    context_text = "\n\n---\n\n".join(context_blocks)

    # ── 3. Assemble the full system prompt ───────────────────────────────────
    # This is the most important part: we give the LLM:
    #   a) Its role and tone (persona instructions)
    #   b) Hard rules to prevent hallucination
    #   c) The actual document content to base the answer on
    system_prompt = (
        f"{persona_instruction}\n\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        "CRITICAL RULES — FOLLOW THESE EXACTLY:\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        "1. Base your entire response ONLY on the KNOWLEDGE BASE CONTEXT provided below.\n"
        "2. Do NOT use outside knowledge, assumptions, or invented information.\n"
        "3. If the context does not contain enough information to answer, say:\n"
        "   'I don't have enough information in our knowledge base to answer this precisely. "
        "Let me connect you with a specialist.'\n"
        "4. Do not make up URLs, email addresses, phone numbers, or feature names.\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
        "KNOWLEDGE BASE CONTEXT:\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        f"{context_text}\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    )

    # ── 4. Call Gemini ────────────────────────────────────────────────────────
    client = genai.Client(api_key=GEMINI_API_KEY)

    try:
        response = client.models.generate_content(
            model=GEMINI_CHAT_MODEL,
            contents=user_query,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=GENERATOR_TEMPERATURE,
            )
        )
        return response.text

    except Exception as e:
        logger.error(f"Response generation failed: {e}")
        return (
            "I'm sorry, I'm experiencing a technical issue and cannot generate a response right now. "
            "Please try again in a moment, or contact our support team directly."
        )


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    fake_chunks = [
        {
            "text": "To reset your password: go to app.example.com/login, click 'Forgot Password?', enter your email, check your inbox for a reset link (expires in 30 minutes), and set a new password.",
            "source": "password_reset_guide.pdf",
            "score": 0.87,
        }
    ]

    for persona in ["Technical Expert", "Frustrated User", "Business Executive"]:
        print(f"\n{'='*60}")
        print(f"PERSONA: {persona}")
        print('='*60)
        response = generate_response(
            user_query="How do I reset my password?",
            persona=persona,
            context_chunks=fake_chunks,
        )
        print(response)
