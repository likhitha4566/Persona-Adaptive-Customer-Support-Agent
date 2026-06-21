# 🤖 Persona-Adaptive Customer Support Agent

An intelligent AI-powered customer support agent that automatically detects the user's communication persona and adapts its response style accordingly. Built with Google Gemini, ChromaDB, LangChain, and Streamlit.

---

## 📋 Project Overview

This system eliminates the one-size-fits-all problem in AI support tools. A software engineer asking about a 401 error needs code blocks and root cause analysis. A frustrated customer who can't log in needs empathy and short, clear steps. A VP asking about SLA impact needs a two-sentence executive summary.

This agent detects which type of person is asking — and responds accordingly.

**Core workflow:**
```
User Message
  → Persona Detection (Gemini structured output)
  → RAG Retrieval (ChromaDB cosine similarity)
  → Escalation Check (confidence threshold + topic detection)
  → Adaptive Response Generation (persona-specific prompt)
  → Streamlit UI display (persona badge, sources, escalation status)
```

---

## ✨ Features

- **Automatic Persona Detection** — Classifies users as Technical Expert, Frustrated User, or Business Executive using Gemini structured JSON output
- **RAG Pipeline** — Chunks, embeds, and indexes 15 support documents; retrieves the most relevant passages for each query
- **Adaptive Responses** — Three distinct prompt templates ensuring tone, depth, and format match what each persona needs
- **Human Escalation** — Detects low-confidence retrievals and sensitive topics (billing, legal, fraud); generates structured handoff JSON
- **Source Transparency** — Every response shows which documents were retrieved and their relevance scores
- **Persistent Vector DB** — ChromaDB stores embeddings to disk; no re-indexing on every startup
- **Professional Streamlit UI** — Chat interface with persona badges, source chips, score bars, and expandable handoff summaries

---

## 🏗️ Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                        Streamlit UI (app.py)                    │
└───────────────────────┬─────────────────────────────────────────┘
                        │ user message
                        ▼
         ┌──────────────────────────┐
         │   classifier.py          │  Gemini → structured JSON
         │   Persona Detection      │  → "Technical Expert" (0.91)
         └──────────┬───────────────┘
                    │
                    ▼
         ┌──────────────────────────┐
         │   rag_pipeline.py        │
         │   1. Embed query         │  Gemini text-embedding-004
         │   2. ChromaDB search     │  cosine similarity
         │   3. Return top-K chunks │  with source + score
         └──────────┬───────────────┘
                    │
                    ▼
         ┌──────────────────────────┐
         │   escalator.py           │
         │   • Score < 0.45?        │──► YES → generate_handoff_summary()
         │   • Sensitive topic?     │         → JSON to human agent
         │   • No docs found?       │
         └──────────┬───────────────┘
                    │ NO (sufficient confidence)
                    ▼
         ┌──────────────────────────┐
         │   generator.py           │  Gemini with persona-specific
         │   Adaptive Response       │  system prompt + context
         └──────────┬───────────────┘
                    │
                    ▼
         ┌──────────────────────────┐
         │   Streamlit display      │  Persona badge, sources,
         │                          │  response, escalation panel
         └──────────────────────────┘
```

---

## 🗂️ Project Structure

```
persona-support-agent/
│
├── data/                           # Knowledge base documents
│   ├── api_authentication.md       # Bearer token auth guide
│   ├── api_rate_limiting.txt       # Rate limits and backoff
│   ├── billing_policy.txt          # Subscription + refund policy
│   ├── database_connectivity.txt   # DB connection troubleshooting
│   ├── account_recovery.txt        # Password reset + lockout
│   ├── subscription_management.txt # Plan upgrades/downgrades
│   ├── integration_troubleshooting.md  # Zapier, Slack, Google
│   ├── onboarding_guide.txt        # New user setup steps
│   ├── security_compliance.txt     # SOC2, GDPR, MFA, audit logs
│   ├── performance_optimization.txt # Speed and upload issues
│   ├── sla_uptime_policy.txt       # SLA tiers and credit policy
│   ├── data_export_migration.txt   # Data portability and GDPR
│   ├── team_management.md          # Roles, permissions, SSO
│   ├── error_codes_reference.txt   # API error codes guide
│   ├── faq.md                      # General FAQ
│   └── password_reset_guide.pdf    # ← Required PDF document
│
├── src/
│   ├── __init__.py
│   ├── config.py                   # All thresholds and settings
│   ├── classifier.py               # Persona detection (Gemini)
│   ├── rag_pipeline.py             # Ingest, embed, retrieve
│   ├── generator.py                # Adaptive response generation
│   └── escalator.py                # Escalation logic + handoff JSON
│
├── chroma_db/                      # ChromaDB persistent storage (auto-created)
├── app.py                          # Streamlit web interface
├── requirements.txt
├── .env.example                    # API key template
├── .gitignore
└── README.md
```

---

## 🧠 Tech Stack

| Component | Technology | Version |
|-----------|-----------|---------|
| Language | Python | 3.11+ |
| LLM | Google Gemini 2.5 Flash | via google-genai |
| Embeddings | Gemini text-embedding-004 | 768 dimensions |
| Vector DB | ChromaDB | ≥ 0.5.0 |
| Chunking | LangChain RecursiveCharacterTextSplitter | ≥ 0.3.0 |
| PDF parsing | pypdf | ≥ 4.0.0 |
| UI | Streamlit | ≥ 1.40.0 |
| Env management | python-dotenv | ≥ 1.0.0 |

---

## 🎭 Persona Detection Strategy

**Classification method:** Gemini LLM with structured JSON output (`response_schema`)

**Why LLM instead of keyword rules?**
A rule like `if "API" in text → Technical Expert` breaks for messages like
*"our vendor's API changes are affecting our business timeline"* (should be Business Executive).
LLMs understand semantic context, not just keywords.

**Prompt design:**
The classifier prompt lists concrete signals for each persona:
- Technical Expert: uses jargon (token, endpoint, config, debug), cites error codes
- Frustrated User: emotional language, urgency markers, repeated complaints
- Business Executive: mentions impact/ROI/SLA/timeline, outcome-focused brevity

**Output:** Strict JSON `{ "persona": "...", "confidence": 0.0–1.0, "reasoning": "..." }`

---

## 🔍 RAG Pipeline Design

**Document ingestion:**
1. `.txt` and `.md` files: read with Python's built-in `open()`
2. `.pdf` files: page-by-page extraction via `pypdf.PdfReader`

**Chunking strategy:**
- Algorithm: `RecursiveCharacterTextSplitter` — splits on `\n\n` → `\n` → ` ` → `""`
- Chunk size: **500 characters** — one complete procedure or policy paragraph
- Chunk overlap: **50 characters** — prevents procedures from breaking across boundaries

**Embedding model:** `text-embedding-004` — 768-dimensional semantic vectors

**Vector database:** ChromaDB with cosine similarity metric, persisted to `./chroma_db/`

**Retrieval:**
- Query is embedded with the same model
- Cosine distance computed between query vector and all stored chunk vectors
- Top-4 chunks returned with confidence = `1.0 - cosine_distance`

---

## 🚨 Escalation Logic

Escalation is triggered when **any** of these conditions are true:

| Trigger | Threshold | Reason |
|---------|-----------|--------|
| No documents retrieved | 0 chunks | Knowledge base has no relevant content |
| Low retrieval confidence | score < 0.45 | Guessing would be worse than escalating |
| Sensitive topic detected | keyword match | Billing, refund, legal, fraud require human judgment |

**Configurable:** All thresholds and sensitive topic keywords live in `src/config.py`

**Handoff JSON includes:**
- Escalation timestamp and reason
- Detected persona and confidence
- Issue summary
- Conversation history (last 6 turns)
- Retrieved documents and their scores
- Actions already attempted by the AI
- Recommended next steps for the human agent
- Priority level (P1 Critical / P2 High / P3 Normal)

---

## 🚀 Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/your-username/persona-support-agent.git
cd persona-support-agent
```

### 2. Create and activate virtual environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Set up your Gemini API key
```bash
# Copy the template
cp .env.example .env

# Open .env and replace the placeholder with your real key
# Get your key from: https://aistudio.google.com/app/apikey
```

Your `.env` should look like:
```
GEMINI_API_KEY="AIza..."
```

### 5. Run the application
```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

> **First run:** The app will automatically ingest all documents in `/data` and build the ChromaDB index. This takes ~30–60 seconds. Subsequent runs load from disk instantly.

---

## 🔑 Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `GEMINI_API_KEY` | ✅ Yes | Google Gemini API key from [AI Studio](https://aistudio.google.com/app/apikey) |

---

## 💬 Example Queries

| Query | Expected Persona | Expected Behaviour |
|-------|-----------------|-------------------|
| `"My API key returns 401 Unauthorized. I'm sending the Bearer token in the Authorization header."` | Technical Expert | Root cause analysis, exact header format, code examples |
| `"I've been trying to log in for an hour and NOTHING works!! I'm losing my mind!"` | Frustrated User | Empathetic opening, very short numbered steps, reassuring tone |
| `"How does this outage affect our SLA commitments and when will it be resolved?"` | Business Executive | Two-sentence summary, timeline, no technical details |
| `"I was charged twice this month. I want a full refund immediately."` | Frustrated User | **Escalation triggered** (billing + refund detected) → structured handoff JSON |
| `"How do I set up SCIM provisioning with Azure AD?"` | Technical Expert | Detailed SCIM configuration steps from security docs |

---

## ⚠️ Known Limitations

- **Knowledge base is fixed:** Agent can only answer from the 15 provided documents. Out-of-scope queries will escalate or give partial answers.
- **No conversation memory between sessions:** Chat history is stored in Streamlit session state (RAM) and resets when the browser tab closes.
- **API rate limits:** Gemini free tier has rate limits. For high-traffic use, implement the exponential backoff shown in the API rate limiting doc.
- **PDF extraction quality:** PDFs with scanned images (not selectable text) will not extract correctly. All docs here are text-based.
- **Single-turn persona detection:** Persona is re-classified on every message independently; it does not track persona drift across a conversation.

---

## 🔮 Future Improvements

- [ ] Multi-turn conversation memory using a message store (Redis or SQLite)
- [ ] LangGraph workflow for more complex agent reasoning chains
- [ ] Sentiment analysis to detect escalating frustration over multiple turns
- [ ] Admin dashboard with query analytics and escalation metrics
- [ ] Support for DOCX and HTML documents in the knowledge base
- [ ] Feedback collection (thumbs up/down) to improve retrieval over time
- [ ] Streaming responses for faster perceived latency
- [ ] Integration with real ticketing systems (Zendesk, Freshdesk) for handoff

---

## 📹 Demo

*Screen recording link: [Add your Loom/YouTube link here]*

---

## 👨‍💻 Author

Built as an AI Engineering Intern assignment — demonstrating practical application of LLMs, RAG, prompt engineering, vector databases, and human-in-the-loop AI systems.
