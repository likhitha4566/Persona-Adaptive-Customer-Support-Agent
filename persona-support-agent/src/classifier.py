"""
classifier.py — Persona Detection Engine

WHAT THIS FILE DOES:
  Takes a raw user message and returns which of the three personas the user is.
  It calls the Gemini API and asks it to output structured JSON — not free text.

WHY USE THE LLM FOR CLASSIFICATION INSTEAD OF RULES?
  Rule-based systems ("if 'API' in text → Technical") fail on nuanced language.
  A LLM understands context: "our system latency is impacting quarterly targets"
  should classify as Business Executive even though it has no explicit "executive" keyword.

HOW STRUCTURED OUTPUT WORKS:
  We pass `response_schema` to Gemini, which forces the model to return JSON
  that exactly matches our schema — no markdown fences, no extra text.
  This means we can json.loads() the response directly without any cleanup.
"""

import os
import json
import logging
from google import genai
from google.genai import types

from src.config import GEMINI_API_KEY, GEMINI_CHAT_MODEL, CLASSIFIER_TEMPERATURE, PERSONAS

logger = logging.getLogger(__name__)


def classify_persona(user_message: str) -> dict:
    """
    Classify the user's message into one of three support personas.

    Args:
        user_message: The raw text the user typed into the chat.

    Returns:
        A dict with three keys:
          - "persona":    str  — one of ["Technical Expert", "Frustrated User", "Business Executive"]
          - "confidence": float — model's self-reported confidence, 0.0 to 1.0
          - "reasoning":  str  — a one-sentence explanation of why this persona was chosen
    
    Example return value:
        {
            "persona": "Technical Expert",
            "confidence": 0.92,
            "reasoning": "User asks about bearer token headers and error codes — classic dev language."
        }
    """

    # ── 1. Build the Gemini client ────────────────────────────────────────────
    # genai.Client is the new Google Gen AI SDK (google-genai package).
    # It is different from the older google-generativeai package.
    client = genai.Client(api_key=GEMINI_API_KEY)

    # ── 2. Write the system instruction ──────────────────────────────────────
    # This tells Gemini its role and gives it the classification rules.
    # We separate system instruction from user content so the model treats
    # them differently: instructions are authoritative, content is data.
    system_instruction = (
        "You are an advanced customer persona classification engine. "
        "Your task is to read a support message and classify the sender into "
        "exactly one of these three personas:\n\n"
        "1. 'Technical Expert':\n"
        "   - Uses technical jargon: API, token, endpoint, logs, configuration, debug\n"
        "   - Asks detailed questions about how things work\n"
        "   - Mentions error codes, stack traces, or system behavior\n\n"
        "2. 'Frustrated User':\n"
        "   - Uses emotional or urgent language: 'nothing works', 'I've tried everything'\n"
        "   - Expresses frustration, anger, or helplessness\n"
        "   - May use exclamation marks or capitals for emphasis\n"
        "   - Focuses on the problem's impact on them personally\n\n"
        "3. 'Business Executive':\n"
        "   - Focuses on business impact, operations, ROI, or timelines\n"
        "   - Uses words like 'operations', 'SLA', 'timeline', 'team', 'business'\n"
        "   - Prefers concise, outcome-oriented communication\n"
        "   - May mention customers, revenue, or company reputation\n\n"
        "Respond ONLY with the JSON structure — no preamble, no explanation outside JSON."
    )

    # ── 3. Define the response schema ────────────────────────────────────────
    # This is JSON Schema notation. Gemini will enforce this structure.
    # "enum" ensures "persona" can only be one of our three exact strings.
    response_schema = {
        "type": "OBJECT",
        "properties": {
            "persona": {
                "type": "STRING",
                "enum": PERSONAS,
                "description": "The classified persona of the customer"
            },
            "confidence": {
                "type": "NUMBER",
                "description": "Confidence score from 0.0 to 1.0"
            },
            "reasoning": {
                "type": "STRING",
                "description": "One-sentence explanation of why this persona was chosen"
            }
        },
        "required": ["persona", "confidence", "reasoning"]
    }

    # ── 4. Call the Gemini API ────────────────────────────────────────────────
    # response_mime_type="application/json" tells Gemini to format output as JSON.
    # Combined with response_schema, this guarantees parseable, valid JSON output.
    try:
        response = client.models.generate_content(
            model=GEMINI_CHAT_MODEL,
            contents=user_message,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                response_mime_type="application/json",
                response_schema=response_schema,
                temperature=CLASSIFIER_TEMPERATURE,
            )
        )

        # ── 5. Parse and return the result ───────────────────────────────────
        result = json.loads(response.text)
        logger.info(f"Classified as: {result['persona']} (confidence: {result['confidence']:.2f})")
        return result

    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse classifier JSON response: {e}")
        # Fallback: default to Frustrated User with low confidence
        return {
            "persona": "Frustrated User",
            "confidence": 0.5,
            "reasoning": "Classification failed; defaulting to empathetic response mode."
        }

    except Exception as e:
        logger.error(f"Classifier API call failed: {e}")
        return {
            "persona": "Frustrated User",
            "confidence": 0.5,
            "reasoning": f"Classification unavailable: {str(e)}"
        }


# ── Quick test when running this file directly ────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    test_cases = [
        "I'm getting a 401 Unauthorized error when I include my Bearer token. The JWT payload looks correct but auth keeps failing.",
        "Nothing is working!! I've been trying for hours and I still can't log in. This is completely unacceptable!",
        "How does this outage impact our SLA commitments and what is the estimated resolution timeline?",
    ]

    for msg in test_cases:
        print(f"\nMessage: {msg[:70]}...")
        result = classify_persona(msg)
        print(f"Result: {json.dumps(result, indent=2)}")
