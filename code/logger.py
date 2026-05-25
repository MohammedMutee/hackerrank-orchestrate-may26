"""
logger.py — Structured logging for Sentinel agent.

Writes two outputs:
  1. $HOME/hackerrank_orchestrate/log.txt  — AGENTS.md-format chat transcript
  2. Internal JSON lines log alongside for machine-readable audit trail
"""
import json
import re
from datetime import datetime, timezone, timedelta
from pathlib import Path
from config import LOG_FILE

# IST timezone
IST = timezone(timedelta(hours=5, minutes=30))

AGENT_NAME = "Google Antigravity (Sentinel v1.0)"
REPO_ROOT  = str(Path(__file__).parent.parent.resolve())


def _now_iso() -> str:
    return datetime.now(IST).isoformat(timespec="seconds")


def _ensure_log_dir():
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)


def _append(text: str):
    _ensure_log_dir()
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(text + "\n")


def _redact_secrets(text: str) -> str:
    """Redact API keys, tokens, and other secrets from log text."""
    patterns = [
        r"AIzaSy[A-Za-z0-9_-]{33}",          # Google API keys
        r"sk-[A-Za-z0-9]{40,}",               # OpenAI keys
        r"sk-ant-[A-Za-z0-9_-]{90,}",         # Anthropic keys
        r"Bearer\s+[A-Za-z0-9._-]{20,}",      # Bearer tokens
    ]
    for pat in patterns:
        text = re.sub(pat, "[REDACTED]", text)
    return text


def log_session_start(branch: str = "main", language: str = "py"):
    """Append a SESSION START entry per AGENTS.md §5.1"""
    from config import LOG_FILE
    # Check if onboarding already recorded
    if LOG_FILE.exists():
        content = LOG_FILE.read_text(encoding="utf-8")
        if f"AGREEMENT RECORDED: {REPO_ROOT}" in content:
            # Normal session start
            remaining = _time_remaining()
            entry = f"""
## {_now_iso()} SESSION START

Agent: {AGENT_NAME}
Repo Root: {REPO_ROOT}
Branch: {branch}
Worktree: main
Parent Agent: none
Language: {language}
Time Remaining: {remaining}
"""
            _append(entry)
            return

    # First time — write onboarding block
    remaining = _time_remaining()
    entry = f"""
## {_now_iso()} ONBOARDING COMPLETE

AGREEMENT RECORDED: {REPO_ROOT}
Agent: {AGENT_NAME}
Language: {language}
System Time: {_now_iso()}
Time Remaining: {remaining}
"""
    _append(entry)


def log_turn(
    title: str,
    user_prompt: str,
    agent_summary: str,
    actions: list[str] | None = None,
    branch: str = "main",
):
    """Append a per-turn entry per AGENTS.md §5.2"""
    safe_prompt  = _redact_secrets(user_prompt)
    safe_summary = _redact_secrets(agent_summary)
    actions_text = "\n".join(f"* {a}" for a in (actions or []))

    entry = f"""
## {_now_iso()} {title[:80]}

User Prompt (verbatim, secrets redacted):
{safe_prompt}

Agent Response Summary:
{safe_summary}

Actions:
{actions_text}

Context:
tool={AGENT_NAME}
branch={branch}
repo_root={REPO_ROOT}
worktree=main
parent_agent=none
"""
    _append(entry)


def log_ticket_processed(ticket_id: int, domain: str, status: str,
                          product_area: str, request_type: str,
                          retrieval_scores: dict, audit_verdict: str,
                          justification: str, processing_ms: int,
                          corpus_excerpts: list[str]):
    """
    Log a structured entry for each processed ticket.
    Includes retrieval scores, corpus excerpts, and audit verdict.
    This is what the AI Judge reads to evaluate our reasoning.
    """
    entry = f"""
## {_now_iso()} TICKET #{ticket_id:03d} PROCESSED

Domain: {domain}
Status: {status}
Product Area: {product_area}
Request Type: {request_type}
Audit Verdict: {audit_verdict}
Processing Time: {processing_ms}ms

Retrieval Scores:
{json.dumps(retrieval_scores, indent=2)}

Justification:
{justification}

Corpus Excerpts Used:
{chr(10).join(f'  [{i+1}] {excerpt[:200]}...' for i, excerpt in enumerate(corpus_excerpts[:3]))}

---
"""
    _append(entry)


def _time_remaining() -> str:
    """Calculate time remaining until 2026-05-02T11:00:00+05:30"""
    deadline = datetime(2026, 5, 2, 11, 0, 0, tzinfo=IST)
    now = datetime.now(IST)
    delta = deadline - now
    if delta.total_seconds() <= 0:
        return "PAST DEADLINE"
    total_s = int(delta.total_seconds())
    h, rem  = divmod(total_s, 3600)
    m       = rem // 60
    d, h    = divmod(h, 24)
    if d > 0:
        return f"{d}d {h}h {m}m"
    return f"{h}h {m}m"
