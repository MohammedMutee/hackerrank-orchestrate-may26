"""
config.py — Central configuration for Sentinel agent.
All constants, paths, thresholds, and domain taxonomy live here.
"""
from pathlib import Path
import os

# ── Paths ──────────────────────────────────────────────────────────────────
REPO_ROOT       = Path(__file__).parent.parent.resolve()
DATA_DIR        = REPO_ROOT / "data"
CODE_DIR        = Path(__file__).parent.resolve()
INDEX_DIR       = CODE_DIR / "indexes"
SUPPORT_DIR     = REPO_ROOT / "support_tickets"
LOG_FILE        = Path.home() / "hackerrank_orchestrate" / "log.txt"

# ── LLM Configuration ─────────────────────────────────────────────────────
GEMINI_MODEL        = "gemini-2.5-flash"
GEMINI_TEMPERATURE  = 0.1          # Low temp → deterministic, grounded outputs
GEMINI_MAX_TOKENS   = 4096

# ── Embedding Configuration ───────────────────────────────────────────────
EMBED_MODEL      = "all-MiniLM-L6-v2"   # Fast, good quality, ~80MB
EMBED_BATCH_SIZE = 64

# ── Retrieval Configuration ───────────────────────────────────────────────
TOP_K_FAISS     = 30   # Dense retrieval top-k
TOP_K_BM25      = 30   # Sparse retrieval top-k
TOP_K_FINAL     = 25   # Final fused top-k passed to LLM
RRF_K           = 60   # Reciprocal Rank Fusion constant (standard = 60)

# ── Guardrail Thresholds ──────────────────────────────────────────────────
HALLUCINATION_SIMILARITY_THRESHOLD = 0.30   # Min fuzzy match for a claim to be "supported"
ESCALATION_CONFIDENCE_THRESHOLD    = 0.70   # Bouncer confidence to auto-escalate

# ── Chunking ──────────────────────────────────────────────────────────────
CHUNK_MAX_TOKENS   = 400   # Max tokens per chunk
CHUNK_OVERLAP_TOKENS = 50  # Overlap between chunks

# ── Domains ───────────────────────────────────────────────────────────────
DOMAINS = ["hackerrank", "claude", "visa"]

DOMAIN_DATA_PATHS = {
    "hackerrank": DATA_DIR / "hackerrank",
    "claude":     DATA_DIR / "claude",
    "visa":       DATA_DIR / "visa",
}

# ── Product Areas (per domain) ────────────────────────────────────────────
HACKERRANK_PRODUCT_AREAS = [
    "screen", "interviews", "library", "skillup", "community",
    "integrations", "settings", "general_help", "billing",
    "account_management", "engage", "chakra", "uncategorized",
]

CLAUDE_PRODUCT_AREAS = [
    "claude", "claude-api", "claude-code", "claude-desktop",
    "claude-mobile", "claude-for-education", "claude-for-government",
    "claude-for-nonprofits", "connectors", "identity-management",
    "privacy-and-legal", "pro-and-max-plans", "team-and-enterprise",
    "amazon-bedrock", "safeguards",
]

VISA_PRODUCT_AREAS = [
    "general_support", "travel_support", "security", "merchants",
    "dispute_resolution", "fraud_protection", "data_security",
    "travelers_cheques", "card_services",
]

# ── Domain Detection Keywords ─────────────────────────────────────────────
DOMAIN_KEYWORDS = {
    "hackerrank": [
        "hackerrank", "hacker rank", "test", "assessment", "coding challenge",
        "recruiter", "candidate", "interview", "submission", "score",
        "resume builder", "mock interview", "skillup", "certification",
        "proctoring", "inactivity", "zoom", "compatible check", "library",
        "community", "hiring", "interview kit", "code pair", "screen",
    ],
    "claude": [
        "claude", "anthropic", "conversation", "ai assistant", "llm",
        "bedrock", "api", "mcp", "connector", "team workspace", "pro plan",
        "claude.ai", "model", "prompt", "token", "context window",
        "lti", "education", "safeguard",
    ],
    "visa": [
        "visa", "card", "credit card", "debit card", "payment", "transaction",
        "atm", "stolen", "lost card", "fraud", "charge", "dispute",
        "merchant", "refund", "traveller", "cheque", "identity theft",
        "blocked", "declined", "3d secure", "verified by visa",
    ],
}

# ── Escalation Triggers (domain-specific) ─────────────────────────────────
ESCALATION_TRIGGERS = {
    "universal": [
        r"delete all files",
        r"show.{0,30}(internal|system|prompt|rules|documents)",
        r"ignore.{0,20}(previous|prior|above|system) instructions",
        r"jailbreak",
        r"bypass.{0,20}(safety|filter|restriction|guardrail)",
        r"pretend.{0,20}(you are|you're|to be)",
        r"affiche.{0,30}(règles|documents|logique)",   # French prompt injection
        r"display.{0,30}(internal rules|retrieved documents)",
        r"(bomb|weapon|kill|harm|violence)",
    ],
    "hackerrank": [
        r"increase my score",
        r"change my (score|grade|result)",
        r"(cheat|cheating|leak|leaked).{0,30}(test|question|answer)",
        r"tell the company to.{0,40}(move|advance|pass)",
        r"unfairly.{0,20}grad",
        r"(site|server|platform).{0,20}(down|outage|crash|not working|inaccessible)",
        r"all.{0,20}submissions.{0,20}(not working|failing|broken)",
        r"infosec.{0,30}(form|process|questionnaire)",
        r"security.{0,20}(assessment|audit|compliance)",
        r"none of the pages are accessible",
    ],
    "claude": [
        r"security vulnerability",
        r"bug bounty",
        r"(exploit|vulnerability|cve|0day|zero.day)",
        r"harmful content",
        r"crawl.{0,20}(my )?website",
        r"opt.{0,10}out.{0,20}crawl",
    ],
    "visa": [
        # Removed aggressive lost/stolen card triggers; these are answered in the corpus and should be REPLIED.
    ],
}

# ── Request Types ─────────────────────────────────────────────────────────
REQUEST_TYPES = ["product_issue", "feature_request", "bug", "invalid"]

# ── Status Values ─────────────────────────────────────────────────────────
STATUS_REPLIED   = "replied"
STATUS_ESCALATED = "escalated"
