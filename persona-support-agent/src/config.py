"""
config.py — Central configuration for the Persona-Adaptive Support Agent.

WHY THIS FILE EXISTS:
  Every important number and setting lives here. This means:
  - You can tune behaviour without hunting through 5 files
  - The meaning of every threshold is documented in one place
  - Your teammates (and interviewers) can understand the system just by reading this
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load the .env file so os.environ picks up GEMINI_API_KEY
load_dotenv()

# ─── Paths ────────────────────────────────────────────────────────────────────

# Root of the project (the folder that contains src/, data/, app.py, etc.)
PROJECT_ROOT = Path(__file__).parent.parent

# Where all the support documents live
DATA_DIR = PROJECT_ROOT / "data"

# Where ChromaDB will persist the vector index between sessions
CHROMA_DIR = str(PROJECT_ROOT / "chroma_db")

# ─── Gemini API ───────────────────────────────────────────────────────────────

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

# The model used for chat/generation (text responses)
GEMINI_CHAT_MODEL = "gemini-2.5-flash"

# The model used for turning text into vectors (embeddings)
# text-embedding-004 produces 768-dimensional vectors
GEMINI_EMBEDDING_MODEL = "text-embedding-004"

# ─── ChromaDB ─────────────────────────────────────────────────────────────────

# Name of the collection inside ChromaDB that holds our support documents
CHROMA_COLLECTION_NAME = "support_kb"

# ─── RAG Retrieval Parameters ─────────────────────────────────────────────────

# How many document chunks to retrieve for each user query.
# More chunks = more context for the LLM, but also a larger prompt (slower + costlier).
# 3–5 is the sweet spot for most support use-cases.
TOP_K_RESULTS = 4

# ─── Chunking Parameters ──────────────────────────────────────────────────────

# Each chunk is at most this many characters.
# 500 chars ≈ 80–100 words — enough for one complete thought / procedure step.
CHUNK_SIZE = 500

# Adjacent chunks share this many characters of overlap.
# WHY: If a procedure spans a chunk boundary, the overlap ensures neither
#      chunk is missing critical context (e.g., "Step 5" that refers to "Step 4").
CHUNK_OVERLAP = 50

# ─── Escalation Thresholds ────────────────────────────────────────────────────

# The minimum retrieval confidence we accept before escalating to a human.
# ChromaDB returns a cosine distance (0 = identical, 2 = opposite).
# We convert distance → confidence as: confidence = 1 - distance
# So a distance of 0.55 → confidence of 0.45.
# If the best chunk we found has confidence < this value, escalate.
CONFIDENCE_THRESHOLD = 0.45

# Topics that always trigger escalation regardless of confidence score.
# These are sensitive areas where an AI response could cause harm or liability.
SENSITIVE_TOPICS = [
    "billing dispute",
    "refund",
    "chargeback",
    "legal",
    "lawsuit",
    "account termination",
    "data breach",
    "fraud",
    "unauthorized charge",
    "cancel subscription",
]

# ─── Personas ─────────────────────────────────────────────────────────────────

PERSONAS = ["Technical Expert", "Frustrated User", "Business Executive"]

# ─── LLM Generation Settings ──────────────────────────────────────────────────

# Temperature controls randomness: 0.0 = deterministic, 1.0 = very random.
# For persona classification we want the same answer every time → 0.1
CLASSIFIER_TEMPERATURE = 0.1

# For response generation, a small amount of creativity is fine → 0.2
GENERATOR_TEMPERATURE = 0.2
