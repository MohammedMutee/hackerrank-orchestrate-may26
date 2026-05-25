# Sentinel — Multi-Domain Support Triage Agent

A production-grade, terminal-based AI support triage system for three domains:
**HackerRank** · **Claude** · **Visa**

---

## Quick Start

```bash
# 1. Create and activate the virtual environment
cd code/
python -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate.bat    # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure your API key
cp ../.env.example ../.env
# Edit ../.env and set GOOGLE_API_KEY=your_key_here

# 4. Build the corpus search index (run ONCE — takes ~5 min)
python build_index.py

# 5. Process all support tickets
python main.py

# Output written to: support_tickets/output.csv
# Log written to:    ~/hackerrank_orchestrate/log.txt
```

---

## Architecture

Sentinel uses a **4-agent state machine** with no human intervention:

```
Ticket → BOUNCER → LIBRARIAN → SPOKESPERSON → AUDITOR → Output
```

| Agent | Module | Role |
|---|---|---|
| BOUNCER | `triage.py` | Domain detection + safety/escalation triggers |
| LIBRARIAN | `retrieval.py` | Hybrid FAISS + BM25 search (RRF fusion) |
| SPOKESPERSON | `generation.py` | Gemini 1.5 Flash CoT reply drafting |
| AUDITOR | `guardrails.py` | Anti-hallucination claim checking |
| Orchestrator | `agent.py` | State machine connecting all agents |

See `ARCHITECTURE.md` (repo root) for the full design document.

---

## Usage

```bash
# Process tickets (default: support_tickets/support_tickets.csv)
python main.py

# Custom input/output paths
python main.py --input /path/to/tickets.csv --output /path/to/output.csv

# Validate against sample tickets with known expected outputs
python main.py --validate

# Process a single ticket interactively
python main.py --ticket "My Visa card was stolen" --company Visa
```

---

## Configuration

All tuneable parameters live in `config.py`:

| Parameter | Default | Description |
|---|---|---|
| `GEMINI_MODEL` | `gemini-2.5-flash` | LLM backbone |
| `GEMINI_TEMPERATURE` | `0.1` | Low = deterministic |
| `TOP_K_FINAL` | `6` | Chunks passed to LLM |
| `HALLUCINATION_SIMILARITY_THRESHOLD` | `0.30` | Auditor claim threshold |
| `RRF_K` | `60` | Reciprocal Rank Fusion constant |

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GOOGLE_API_KEY` | ✅ | Gemini 1.5 Flash API key |
| `OPENAI_API_KEY` | ❌ | Optional fallback |
| `ANTHROPIC_API_KEY` | ❌ | Optional fallback |

---

## Project Structure

```
code/
├── main.py          # Entry point + Rich terminal UI
├── agent.py         # Orchestrator state machine
├── triage.py        # BOUNCER: domain detection + escalation triggers
├── retrieval.py     # LIBRARIAN: FAISS + BM25 hybrid search
├── generation.py    # SPOKESPERSON: Gemini CoT reply drafting
├── guardrails.py    # AUDITOR: hallucination detection
├── config.py        # All configuration constants
├── models.py        # Pydantic data schemas
├── logger.py        # AGENTS.md-format structured logger
├── build_index.py   # One-time corpus indexer
├── requirements.txt # Pinned dependencies
└── indexes/         # Generated at build time (gitignored)
    ├── corpus.faiss
    ├── chunks.pkl
    ├── bm25.pkl
    └── metadata.json
```

---

## Output Format

`output.csv` contains one row per input ticket:

| Column | Values | Description |
|---|---|---|
| `status` | `replied` / `escalated` | Final routing decision |
| `product_area` | Domain-specific area | Support category |
| `response` | Text | User-facing reply, grounded in corpus |
| `justification` | Text | Decision reasoning with corpus trace |
| `request_type` | `product_issue` / `feature_request` / `bug` / `invalid` | Ticket classification |

---

## Chat Transcript Logging

Per `AGENTS.md` requirements, every turn is logged to:
```
~/hackerrank_orchestrate/log.txt
```

Each ticket processing event includes:
- Retrieved chunk IDs + FAISS/BM25/RRF scores
- Exact corpus excerpts used
- Auditor verdict + flagged claims

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| `google-generativeai` | 0.8.5 | Gemini 2.5 Flash LLM |
| `sentence-transformers` | 3.4.1 | `all-MiniLM-L6-v2` embeddings |
| `faiss-cpu` | 1.9.0 | Dense vector search |
| `rank-bm25` | 0.2.2 | Sparse keyword search |
| `rich` | 13.9.4 | Terminal UI dashboard |
| `pydantic` | 2.10.6 | Type-safe data models |
| `rapidfuzz` | 3.12.1 | Fast fuzzy string matching |
| `python-dotenv` | 1.0.1 | Environment variable loading |
| `pandas` | 2.2.3 | CSV utilities |
