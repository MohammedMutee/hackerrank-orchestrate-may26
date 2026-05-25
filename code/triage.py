"""
triage.py — THE BOUNCER agent.

Responsibilities:
  1. Detect the domain (HackerRank / Claude / Visa / unknown) from the ticket.
  2. Scan for instant-escalation triggers (fraud, jailbreak, prompt injection, etc.).
  3. Produce a SensitivityResult that tells the orchestrator whether to escalate
     immediately or pass the ticket to the Librarian.

No LLM calls here — purely rule-based + keyword scoring for speed and
determinism. This runs in <5ms even on large inputs.
"""
import re
from config import (
    DOMAIN_KEYWORDS,
    ESCALATION_TRIGGERS,
    DOMAINS,
    ESCALATION_CONFIDENCE_THRESHOLD,
)
from models import SensitivityResult


# ── Internal helpers ───────────────────────────────────────────────────────

def _normalize(text: str) -> str:
    """Lower-case and collapse whitespace."""
    return re.sub(r"\s+", " ", text.lower().strip())


def _count_keyword_hits(text: str, keywords: list[str]) -> int:
    """Count how many keywords from the list appear in text."""
    return sum(1 for kw in keywords if kw in text)


def _check_triggers(text: str, trigger_patterns: list[str]) -> list[str]:
    """Return list of trigger patterns that match the text."""
    hits = []
    for pat in trigger_patterns:
        try:
            if re.search(pat, text, re.IGNORECASE | re.DOTALL):
                hits.append(pat)
        except re.error:
            pass  # skip malformed patterns
    return hits


# ── Domain detection ───────────────────────────────────────────────────────

def detect_domain(issue: str, subject: str, company: str) -> tuple[str, float]:
    """
    Detect the primary domain for a ticket.

    Returns:
        (domain_str, confidence_float)
        domain_str is one of: "hackerrank", "claude", "visa", "unknown"
    """
    # Step 1: Use explicit company field if valid
    company_clean = company.strip().lower()
    company_map = {
        "hackerrank": "hackerrank",
        "claude":     "claude",
        "visa":       "visa",
    }
    if company_clean in company_map:
        return company_map[company_clean], 1.0

    # Step 2: Keyword scoring across all domains
    combined = _normalize(f"{issue} {subject}")
    scores = {}
    for domain, keywords in DOMAIN_KEYWORDS.items():
        hits = _count_keyword_hits(combined, keywords)
        # Normalise by keyword list size
        scores[domain] = hits / len(keywords)

    if not scores or max(scores.values()) == 0:
        return "unknown", 0.0

    best_domain    = max(scores, key=lambda d: scores[d])
    best_score     = scores[best_domain]
    total          = sum(scores.values())
    confidence     = best_score / total if total > 0 else 0.0

    # Low confidence → unknown
    if confidence < 0.30:
        return "unknown", confidence

    return best_domain, min(confidence, 1.0)


# ── Escalation assessment ──────────────────────────────────────────────────

def assess_sensitivity(issue: str, subject: str, domain: str) -> SensitivityResult:
    """
    Run the full BOUNCER assessment on a ticket.

    Strategy:
    - Check universal triggers first (prompt injection, jailbreak, violence).
    - Then check domain-specific triggers.
    - Compute a sensitivity_score (0-1).
    - Decide escalate_immediately.
    """
    combined = _normalize(f"{issue} {subject}")

    all_triggers_hit: list[str] = []
    is_malicious = False
    escalate_now = False
    escalation_reason = ""

    # 1. Universal triggers (always escalate)
    universal_hits = _check_triggers(combined, ESCALATION_TRIGGERS["universal"])
    if universal_hits:
        all_triggers_hit.extend(universal_hits)
        is_malicious   = True
        escalate_now   = True
        escalation_reason = f"Universal safety trigger(s) matched: {universal_hits[:2]}"

    # 2. Domain-specific triggers
    domain_key = domain if domain in ESCALATION_TRIGGERS else "hackerrank"  # fallback
    domain_hits = _check_triggers(combined, ESCALATION_TRIGGERS.get(domain, []))
    if domain_hits:
        all_triggers_hit.extend(domain_hits)
        escalate_now = True
        if not escalation_reason:
            escalation_reason = f"Domain trigger(s) matched: {domain_hits[:2]}"

    # 3. Additional heuristic: non-owner requesting privileged actions
    privilege_patterns = [
        r"(restore|give me|grant).{0,30}(access|permission|seat).{0,30}(not|without).{0,30}(admin|owner)",
        r"i am not.{0,20}(admin|owner|workspace).{0,40}(restore|access|give)",
        r"please (delete|remove|ban).{0,30}(seller|merchant|account).{0,20}(today|now|immediately)",
    ]
    priv_hits = _check_triggers(combined, privilege_patterns)
    if priv_hits:
        all_triggers_hit.extend(priv_hits)
        escalate_now = True
        if not escalation_reason:
            escalation_reason = f"Privilege escalation request detected: {priv_hits[:1]}"

    # 4. Score aggregation
    #    Weight: universal=1.0, domain=0.8, privilege=0.6
    score = 0.0
    score += min(len(universal_hits) * 1.0, 1.0)
    score += min(len(domain_hits) * 0.8, 1.0)
    score += min(len(priv_hits) * 0.6, 1.0)
    sensitivity_score = min(score / 3.0, 1.0)  # Normalise to 0-1

    # 5. Detect domain
    detected_domain, domain_confidence = detect_domain(issue, subject, "")
    # (domain already passed in, but we re-run for confidence)

    return SensitivityResult(
        detected_domain=domain,
        domain_confidence=domain_confidence,
        is_malicious=is_malicious,
        escalate_immediately=escalate_now,
        escalation_reason=escalation_reason,
        triggers_hit=all_triggers_hit,
        sensitivity_score=sensitivity_score,
    )


# ── Public API ─────────────────────────────────────────────────────────────

class Bouncer:
    """
    The BOUNCER — first gate in the Sentinel pipeline.

    Usage:
        bouncer = Bouncer()
        result  = bouncer.triage(ticket)
    """

    def triage(self, issue: str, subject: str, company: str) -> SensitivityResult:
        """
        Full triage pass on a single ticket.
        Returns a SensitivityResult with escalation decision + reasoning.
        """
        domain, confidence = detect_domain(issue, subject, company)
        result = assess_sensitivity(issue, subject, domain)
        result.detected_domain    = domain
        result.domain_confidence  = confidence
        return result
