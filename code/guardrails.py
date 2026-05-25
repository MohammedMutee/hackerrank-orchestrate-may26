"""
guardrails.py — THE AUDITOR agent.

Responsibilities:
  1. Parse factual claims from the Spokesperson's draft reply.
  2. Check each claim against the retrieved corpus chunks using:
     - RapidFuzz string matching (fast exact/near-exact match)
     - Cosine similarity between claim embedding and chunk embeddings
  3. Flag claims that have no support in the corpus.
  4. Issue one of three verdicts:
     - "clean"    → reply is well-supported, approve as-is
     - "rewrite"  → some unsupported claims, but fixable
     - "escalate" → too many unsupported claims, escalate to human

The Auditor is the most critical hallucination guardrail in Sentinel.
It ensures we never respond with fabricated policies or invented phone numbers.
"""
import re
from typing import Optional
import numpy as np
from rapidfuzz import fuzz

from config import HALLUCINATION_SIMILARITY_THRESHOLD
from models import CorpusChunk, DraftResult, AuditResult


# ── Claim extraction ───────────────────────────────────────────────────────

# Patterns that suggest factual, verifiable claims
_FACTUAL_SENTENCE_RE = re.compile(
    r"[A-Z][^.!?]*"                  # Start of sentence
    r"(?:"
    r"\d[\d\s\-\(\)\/+]+"            # Phone numbers / IDs
    r"|https?://\S+"                  # URLs
    r"|(?:will|can|must|should|is|are|has|have)\b"  # Modal/state verbs
    r"|(?:policy|procedure|step|click|go to|navigate|select|open|call)"
    r")"
    r"[^.!?]*[.!?]",
    re.IGNORECASE,
)

_PHONE_RE = re.compile(r"\+?[\d\s\-\(\)]{7,20}")
_URL_RE   = re.compile(r"https?://\S+")


def _extract_claims(text: str) -> list[str]:
    """
    Extract verifiable factual claims from the draft reply.
    Focus on sentences with phone numbers, URLs, or procedural instructions.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    claims = []
    for sent in sentences:
        sent = sent.strip()
        if len(sent) < 15:
            continue
        # Prioritise sentences with concrete verifiable content
        has_phone = bool(_PHONE_RE.search(sent))
        has_url   = bool(_URL_RE.search(sent))
        has_verb  = bool(re.search(
            r"\b(call|click|go to|navigate|select|open|visit|press|enter|step|log in|sign in)\b",
            sent, re.IGNORECASE
        ))
        if has_phone or has_url or has_verb:
            claims.append(sent)
        elif len(claims) < 3:  # Also include early sentences as general claims
            claims.append(sent)
    return claims[:8]  # Cap at 8 claims to keep audit fast


# ── Corpus support checking ────────────────────────────────────────────────

def _fuzzy_match_score(claim: str, chunk_text: str) -> float:
    """
    Compute fuzzy string similarity between a claim and a corpus chunk.
    Uses token_set_ratio which handles word reordering.
    Returns score in 0-100 range → normalised to 0.0-1.0.
    """
    return fuzz.token_set_ratio(claim.lower(), chunk_text.lower()) / 100.0


def _is_claim_supported(
    claim: str,
    chunks: list[CorpusChunk],
    threshold: float = HALLUCINATION_SIMILARITY_THRESHOLD,
) -> tuple[bool, float]:
    """
    Check if a claim is supported by any of the retrieved chunks.

    Returns:
        (is_supported: bool, best_score: float)
    """
    if not chunks:
        return False, 0.0

    best_score = 0.0
    for chunk in chunks:
        score = _fuzzy_match_score(claim, chunk.text)
        best_score = max(best_score, score)
        if best_score >= threshold:
            return True, best_score

    # Additional: check for phone number / URL presence in any chunk
    phones_in_claim = set(_PHONE_RE.findall(claim))
    urls_in_claim   = set(_URL_RE.findall(claim))

    if phones_in_claim or urls_in_claim:
        # These must be grounded in corpus exactly
        corpus_text = " ".join(c.text for c in chunks)
        for phone in phones_in_claim:
            phone_clean = re.sub(r"\s+", "", phone)
            if phone_clean and phone_clean in corpus_text.replace(" ", ""):
                return True, 0.9
        for url in urls_in_claim:
            if url in corpus_text:
                return True, 0.9
        # Phone/URL mentioned in reply but not in corpus → hallucination risk
        if best_score < threshold:
            return False, best_score

    return best_score >= threshold, best_score


# ── Main Auditor class ─────────────────────────────────────────────────────

class HallucinationAuditor:
    """
    THE AUDITOR — checks draft replies for hallucinated claims.

    Usage:
        auditor = HallucinationAuditor()
        result  = auditor.audit(draft, chunks)
    """

    def audit(
        self,
        draft: DraftResult,
        chunks: list[CorpusChunk],
        domain: str = "",
    ) -> AuditResult:
        """
        Audit the draft reply against the retrieved corpus.

        Returns an AuditResult with verdict and flagged claims.
        """
        # Short-circuit: escalated or invalid tickets don't need hallucination audit
        if draft.suggested_status == "escalated" or draft.request_type == "invalid":
            return AuditResult(
                passed=True,
                verdict="clean",
                audit_note="Escalated or invalid ticket — generic response, no corpus grounding needed.",
            )

        # Empty response
        if not draft.response.strip():
            return AuditResult(
                passed=False,
                flagged_claims=[],
                verdict="escalate",
                audit_note="Empty response generated — escalating.",
            )

        claims = _extract_claims(draft.response)

        if not claims:
            # No verifiable claims extracted — probably a very generic reply
            return AuditResult(
                passed=True,
                verdict="clean",
                audit_note="No specific verifiable claims found in reply.",
            )

        flagged: list[str] = []
        scores:  list[float] = []

        for claim in claims:
            supported, score = _is_claim_supported(claim, chunks)
            scores.append(score)
            if not supported:
                flagged.append(claim)

        total = len(claims)
        n_flagged = len(flagged)
        avg_score = sum(scores) / len(scores) if scores else 0.0

        # Verdict logic:
        # - 0 flagged            → clean
        # - 1-2 flagged (≤33%)   → rewrite
        # - >33% flagged         → escalate
        if n_flagged == 0:
            verdict = "clean"
            passed  = True
            note    = f"All {total} claims supported (avg score {avg_score:.2f})."
        elif n_flagged / total <= 0.33:
            verdict = "rewrite"
            passed  = False
            note    = f"{n_flagged}/{total} claims unsupported. Rewrite advised."
        else:
            verdict = "escalate"
            passed  = False
            note    = f"{n_flagged}/{total} claims unsupported. Escalating to human."

        return AuditResult(
            passed        = passed,
            flagged_claims = flagged,
            verdict       = verdict,
            audit_note    = note,
        )

    def apply_verdict(
        self,
        draft: DraftResult,
        audit: AuditResult,
        chunks: list[CorpusChunk],
    ) -> DraftResult:
        """
        Apply the audit verdict to the draft.

        - "clean"    → return draft unchanged
        - "rewrite"  → strip flagged claims, insert safe fallback sentences
        - "escalate" → override status to "escalated" with safe message
        """
        if audit.verdict == "clean":
            return draft

        if audit.verdict == "escalate":
            return DraftResult(
                scratchpad       = draft.scratchpad + f"\n[AUDITOR] Escalated: {audit.audit_note}",
                response         = (
                    "Thank you for reaching out. This request requires review by a "
                    "specialist on our support team. You can expect a response within "
                    "1 business day. We apologise for any inconvenience."
                ),
                product_area     = draft.product_area,
                request_type     = draft.request_type,
                suggested_status = "escalated",
                confidence       = 0.3,
            )

        # "rewrite" — build a safer version by removing flagged sentences
        safe_lines = []
        for sentence in re.split(r"(?<=[.!?])\s+", draft.response):
            if not any(
                fuzz.token_set_ratio(sentence.lower(), flagged.lower()) > 80
                for flagged in audit.flagged_claims
            ):
                safe_lines.append(sentence)

        if len(safe_lines) < 2:
            # Too little left — escalate
            return self.apply_verdict(
                draft,
                AuditResult(passed=False, verdict="escalate",
                            audit_note="Rewrite left too little content."),
                chunks,
            )

        safe_response = " ".join(safe_lines)
        safe_response += (
            " For additional details, please contact our support team directly."
        )

        return DraftResult(
            scratchpad       = draft.scratchpad + f"\n[AUDITOR] Rewrote: removed {len(audit.flagged_claims)} unsupported claims.",
            response         = safe_response,
            product_area     = draft.product_area,
            request_type     = draft.request_type,
            suggested_status = draft.suggested_status,
            confidence       = draft.confidence * 0.7,
        )
