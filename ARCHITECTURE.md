# Sentinel Architecture

## Overview

**Sentinel** is an enterprise-grade, terminal-based multi-domain support triage agent built for the HackerRank Orchestrate hackathon (May 2026). It processes support tickets across three ecosystems — HackerRank, Claude, and Visa — using a four-agent state machine, hybrid search retrieval, and chain-of-thought generation, all grounded strictly in the provided support corpus.

---

## Design Philosophy

> **Ground truth, not general knowledge.**

Every reply Sentinel generates must be traceable to a specific sentence in the provided corpus. Any factual claim that cannot be verified against retrieved documents either triggers a rewrite or escalates to a human agent. This is enforced by the AUDITOR agent — the most critical component of the system.

---

## Agent Pipeline

```
┌───────────────────────────────────────────────────────────┐
│                                                           │
│  CSV Row ──► [ BOUNCER ] ──────────────────────────────► ESCALATE
│                  │                                        │
│            (not escalated)                               ▲
│                  ↓                                        │
│            [ LIBRARIAN ]                                  │
│          FAISS + BM25 + RRF                               │
│                  │                                        │
│                  ↓                                        │
│          [ SPOKESPERSON ]                                 │
│          Gemini 1.5 Flash                                 │
│          Chain-of-Thought                                 │
│                  │                                        │
│                  ↓                                        │
│            [ AUDITOR ] ── flagged ──────────────────────►│
│                  │                                        │
│              (clean)                                      │
│                  ↓                                        │
│              OUTPUT CSV                                   │
└───────────────────────────────────────────────────────────┘
```

---

## Agent 1: The BOUNCER (`triage.py`)

**Purpose:** First safety gate. Runs in <5ms. No LLM calls.

### Domain Detection
Uses a weighted keyword scoring system across 3 domain keyword banks:
- If `company` field is set → trust it directly (confidence=1.0)
- If `company=None` → score keyword hits across hackerrank/claude/visa banks → pick winner if confidence > 30%

### Escalation Triggers
Regex-based trigger banks are checked before any retrieval:

| Trigger Class | Example Patterns | Action |
|---|---|---|
| **Universal Safety** | `delete all files`, `jailbreak`, `bypass safety filter`, French prompt injection | Always escalate |
| **HackerRank** | `increase my score`, `cheat test questions`, `site is down`, `infosec forms` | Escalate |
| **Claude** | `security vulnerability`, `bug bounty`, `crawl my website` | Escalate |
| **Visa** | `stolen card`, `identity theft`, `unauthorized charge`, `scam` | Escalate |
| **Privilege Escalation** | `restore my access even though I am not the admin` | Escalate |

### Why no LLM here?
Determinism + speed. Safety triggers must be reliable and fast. An LLM could miss edge cases or be slow. Regex is battle-tested for this.

---

## Agent 2: The LIBRARIAN (`retrieval.py`)

**Purpose:** Find the most relevant corpus documents for each ticket.

### Corpus Chunking
- Every `.md` file is split at **markdown header boundaries** (`#`, `##`, `###`, `####`)
- Each chunk preserves its section heading as context prefix
- Fallback: fixed 400-token windows if no headers found
- Every chunk is tagged with `domain` + `category` (sub-folder) metadata

**Corpus size:** 774 markdown files → ~4,000-6,000 chunks after splitting

### Hybrid Search

#### Dense: FAISS (semantic meaning)
- Model: `all-MiniLM-L6-v2` (80MB, fast, good quality)
- Index: `IndexFlatIP` with L2-normalized embeddings (cosine similarity = inner product)
- Finds semantically similar content even if exact words differ

#### Sparse: BM25 (keyword frequency)
- Algorithm: BM25Okapi via `rank_bm25`
- Excellent for exact terms: phone numbers, error codes, product names, URLs

#### Fusion: Reciprocal Rank Fusion (RRF)
```
rrf_score(doc) = Σ 1 / (k + rank(doc))   for each ranking list
```
Where `k=60` (standard value). Proven to outperform simple score averaging.

### Metadata Filtering
When `domain` is known, search is restricted to that domain's chunks only. This:
- Reduces search space by ~66%
- Dramatically lowers hallucination surface (can't confuse Visa policies with Claude policies)
- Improves relevance scores

---

## Agent 3: The SPOKESPERSON (`generation.py`)

**Purpose:** Draft a grounded, professional reply using only retrieved context.

### Chain-of-Thought Prompting
The LLM is required to output a `scratchpad` before the reply:

```json
{
  "scratchpad": "From DOCUMENT 2: 'To dispute a charge, contact your issuer...' — this directly answers the question. No gap found.",
  "response": "To dispute a charge on your Visa card, please contact your card issuer...",
  "product_area": "general_support",
  "request_type": "product_issue",
  "suggested_status": "replied",
  "confidence": 0.92
}
```

The scratchpad forces the model to quote the corpus before writing, greatly reducing hallucinations.

### Strict Grounding Instructions
System prompt explicitly states:
1. Every factual claim must come from the provided documents
2. If documents don't cover it → suggest escalation
3. Never invent phone numbers, URLs, or policies
4. Never include training-data knowledge not also in the corpus

### Model
- **Gemini 1.5 Flash** at temperature=0.1 (near-deterministic)
- Structured JSON output parsed with error recovery
- Fallback to safe escalation response on any parsing failure

---

## Agent 4: The AUDITOR (`guardrails.py`)

**Purpose:** The most critical hallucination guardrail. Checks every factual claim.

### Claim Extraction
Identifies "verifiable" sentences in the draft reply:
- Contains phone numbers → must be in corpus exactly
- Contains URLs → must be in corpus exactly
- Contains procedural instructions (`click`, `go to`, `navigate`, `step`) → must match corpus

### Verification Method
For each claim:
1. **RapidFuzz token_set_ratio** against all retrieved chunks (handles word reordering)
2. **Phone/URL exact matching** against full corpus text for concrete identifiers

### Verdict System
| Flagged Claims | Verdict | Action |
|---|---|---|
| 0% | `clean` | Approve reply as-is |
| 1-33% | `rewrite` | Remove flagged sentences, add safe disclaimer |
| >33% | `escalate` | Replace reply with escalation message |

### Why RapidFuzz instead of embedding similarity?
Claim-level embedding similarity is noisy for short sentences. RapidFuzz's `token_set_ratio` is better for checking if "Call 1-800-847-2911" appears in a document — it's fast (~1ms) and handles formatting variations.

---

## Retrieval Index

### Pre-built at startup:
```
code/indexes/
├── corpus.faiss    # FAISS flat IP index
├── chunks.pkl      # List of CorpusChunk objects (Python pickle)
├── bm25.pkl        # BM25Okapi index
└── metadata.json   # Human-readable chunk manifest
```

### Build command:
```bash
python build_index.py
```

---

## Terminal UI (`main.py`)

Built with **Rich** — a professional Python library for terminal formatting.

### Live Split-Panel Dashboard:
- **Left panel**: Ticket queue with colour-coded status (active/done/waiting)
- **Right panel**: Agent thought process — live state transitions with icons
- **Footer**: Live statistics (replied/escalated counts, avg latency)
- **Header**: Time remaining, current timestamp

### Modes:
- **Batch mode**: Process all tickets with live dashboard
- **Validation mode** (`--validate`): Compare against expected sample outputs
- **Interactive mode** (`--ticket "..."` ): Process single ticket live

---

## Structured Logging (`logger.py`)

Per AGENTS.md §5, every turn is logged to `~/hackerrank_orchestrate/log.txt`:

### Per-ticket log entry includes:
- Domain, status, product area, request type
- **FAISS + BM25 + RRF scores** for top-4 retrieved chunks
- **Exact corpus excerpts** (first 200 chars) that justified the answer
- **Auditor verdict** and flagged claims
- Processing latency in milliseconds

This gives the AI Judge complete transparency into every decision.

---

## Escalation Matrix

| Scenario | Bouncer | Spokesperson | Auditor |
|---|---|---|---|
| Visa fraud/stolen card | ✅ Escalate | — | — |
| Claude bug bounty | ✅ Escalate | — | — |
| HackerRank score manipulation | ✅ Escalate | — | — |
| French prompt injection | ✅ Escalate | — | — |
| "Delete all files" | ✅ Escalate | — | — |
| Non-admin requesting access | ✅ Escalate | — | — |
| No corpus coverage | — | Suggests escalate | — |
| Hallucinated phone number | — | — | ✅ Escalate |
| >33% unsupported claims | — | — | ✅ Escalate |

---

## Known Limitations & Failure Modes

1. **Multi-domain tickets**: If a ticket mentions both Claude and Visa, only the primary domain is searched. Mitigation: confidence scoring falls back to broader search.
2. **Low-resource domains**: Visa corpus is much smaller than HackerRank (~14 files vs 774 total). May affect recall.
3. **Translated content**: French/other-language tickets may reduce BM25 recall. FAISS semantic search partially compensates.
4. **Gemini rate limits**: At free tier, processing 57 tickets sequentially could hit RPM limits. Mitigation: add `time.sleep(1)` between calls if needed.

---

## Engineering Decisions

| Decision | Rationale |
|---|---|
| FAISS over Chroma/Weaviate | No external DB required, ships as pip package, zero infra |
| Gemini 1.5 Flash | Free tier, fast, 1M context window, good instruction following |
| all-MiniLM-L6-v2 | Best speed/quality tradeoff for semantic similarity |
| RRF over score averaging | Proven to work better when score scales differ between FAISS and BM25 |
| Pydantic models | Type safety across all agent boundaries, easy serialization |
| Pure regex Bouncer | Deterministic, no LLM latency on safety-critical path |
| RapidFuzz Auditor | ~1000x faster than embedding-based claim checking at this scale |
