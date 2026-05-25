"""
agent.py — THE ORCHESTRATOR.

Connects the four specialized agents in a state machine:

  TRIAGE (Bouncer)
    ↓ if not immediate escalation
  RETRIEVE (Librarian)
    ↓
  DRAFT (Spokesperson)
    ↓
  AUDIT (Auditor)
    ↓
  OUTPUT (AgentOutput)

Also handles callbacks to the Rich terminal UI for live status updates.
"""
import time
from typing import Callable, Optional

from config import STATUS_ESCALATED, STATUS_REPLIED
from models import (
    TicketInput, AgentOutput, SensitivityResult,
    RetrievalResult, DraftResult, AuditResult,
)
from triage import Bouncer
from retrieval import HybridRetriever
from generation import Spokesperson
from guardrails import HallucinationAuditor
import logger


# ── State labels (for Rich UI callbacks) ──────────────────────────────────
class State:
    TRIAGE   = "triage"
    RETRIEVE = "retrieve"
    DRAFT    = "draft"
    AUDIT    = "audit"
    DONE     = "done"


# ── Orchestrator ───────────────────────────────────────────────────────────

class TriageAgent:
    """
    The central orchestrator of the Sentinel pipeline.

    Usage:
        agent = TriageAgent()
        agent.load()  # loads indexes
        output = agent.process_ticket(ticket, status_callback=...)
    """

    def __init__(self):
        self._bouncer    = Bouncer()
        self._librarian  = HybridRetriever()
        self._spox       = None   # lazy: requires model init
        self._auditor    = HallucinationAuditor()
        self._loaded     = False

    def load(self, status_cb: Optional[Callable[[str], None]] = None):
        """Load all indexes and models. Called once at startup."""
        if status_cb:
            status_cb("Loading corpus indexes…")
        self._librarian._load()   # loads FAISS + BM25 + embedding model

        if status_cb:
            status_cb("Initialising Gemini 1.5 Flash…")
        self._spox = Spokesperson()

        self._loaded = True
        if status_cb:
            status_cb("Ready.")

    def process_ticket(
        self,
        ticket: TicketInput,
        status_cb: Optional[Callable[[str, str], None]] = None,
    ) -> AgentOutput:
        """
        Process a single support ticket through the full pipeline.

        Args:
            ticket:    The input ticket.
            status_cb: Optional callback(state, message) for UI updates.

        Returns:
            AgentOutput with all five required fields + rich metadata.
        """
        if not self._loaded:
            self.load()

        t_start = time.time()

        def _notify(state: str, msg: str):
            if status_cb:
                status_cb(state, msg)

        # ── STAGE 1: BOUNCER (Triage) ──────────────────────────────────
        _notify(State.TRIAGE, "Assessing sensitivity & detecting domain…")
        sensitivity: SensitivityResult = self._bouncer.triage(
            issue   = ticket.issue,
            subject = ticket.subject,
            company = ticket.company,
        )
        domain = sensitivity.detected_domain

        # ── STAGE 2: LIBRARIAN (Retrieval) ────────────────────────────
        _notify(State.RETRIEVE, f"Searching {domain} corpus (FAISS + BM25)…")
        query = f"{ticket.subject} {ticket.issue}".strip()
        domain_filter = domain if domain != "unknown" else None
        retrieval: RetrievalResult = self._librarian.search(
            query         = query,
            domain_filter = domain_filter,
            k             = 6,
        )

        # ── STAGE 3: SPOKESPERSON (Draft) ─────────────────────────────
        if sensitivity.escalate_immediately:
            _notify(State.DRAFT, f"Immediate escalation: {sensitivity.escalation_reason}")
        else:
            _notify(State.DRAFT, "Drafting grounded reply…")

        draft: DraftResult = self._spox.draft(
            issue                   = ticket.issue,
            subject                 = ticket.subject,
            domain                  = domain,
            retrieval               = retrieval,
            is_escalated_by_bouncer = sensitivity.escalate_immediately,
            escalation_reason       = sensitivity.escalation_reason,
        )

        # ── STAGE 4: AUDITOR (Guardrail) ──────────────────────────────
        _notify(State.AUDIT, "Auditing for hallucinations…")
        audit: AuditResult = self._auditor.audit(draft, retrieval.chunks, domain)
        final_draft: DraftResult = self._auditor.apply_verdict(
            draft, audit, retrieval.chunks
        )

        # ── Determine final status ─────────────────────────────────────
        if sensitivity.escalate_immediately or audit.verdict == "escalate":
            final_status = STATUS_ESCALATED
        elif final_draft.suggested_status == STATUS_ESCALATED:
            final_status = STATUS_ESCALATED
        else:
            final_status = STATUS_REPLIED

        # ── Build justification ────────────────────────────────────────
        justification = _build_justification(
            sensitivity, retrieval, audit, final_status, domain
        )

        # ── Timing ────────────────────────────────────────────────────
        processing_ms = int((time.time() - t_start) * 1000)
        _notify(State.DONE, f"✓ {final_status.upper()} ({processing_ms}ms)")

        # ── Log to log.txt ─────────────────────────────────────────────
        retrieval_scores = {
            c.chunk_id[:50]: {
                "faiss": round(c.faiss_score, 4),
                "bm25":  round(c.bm25_score, 4),
                "rrf":   round(c.rrf_score, 4),
            }
            for c in retrieval.chunks[:4]
        }
        corpus_excerpts = [c.text[:200] for c in retrieval.chunks[:3]]
        logger.log_ticket_processed(
            ticket_id       = ticket.row_id,
            domain          = domain,
            status          = final_status,
            product_area    = final_draft.product_area,
            request_type    = final_draft.request_type,
            retrieval_scores = retrieval_scores,
            audit_verdict   = audit.verdict,
            justification   = justification,
            processing_ms   = processing_ms,
            corpus_excerpts = corpus_excerpts,
        )

        return AgentOutput(
            row_id           = ticket.row_id,
            status           = final_status,
            product_area     = final_draft.product_area,
            response         = final_draft.response,
            justification    = justification,
            request_type     = final_draft.request_type,
            domain           = domain,
            sensitivity_result = sensitivity,
            retrieval_result   = retrieval,
            audit_result       = audit,
            processing_ms      = processing_ms,
        )


# ── Justification builder ──────────────────────────────────────────────────

def _build_justification(
    sensitivity: SensitivityResult,
    retrieval: RetrievalResult,
    audit: AuditResult,
    final_status: str,
    domain: str,
) -> str:
    """
    Build a concise, traceable justification string.
    This is what the evaluator reads to understand the agent's decision.
    """
    parts = []

    if sensitivity.escalate_immediately:
        parts.append(f"Escalation triggered: {sensitivity.escalation_reason}.")
    
    if retrieval.chunks:
        top_src = retrieval.chunks[0].source_file
        top_rrf = retrieval.chunks[0].rrf_score
        parts.append(
            f"Top corpus match: '{top_src}' (RRF={top_rrf:.3f}, "
            f"FAISS={retrieval.chunks[0].faiss_score:.3f})."
        )
    else:
        parts.append("No relevant corpus documents found.")

    if audit.verdict == "clean":
        parts.append("All reply claims verified against corpus.")
    elif audit.verdict == "rewrite":
        parts.append(f"Reply rewritten: {len(audit.flagged_claims)} unsupported claim(s) removed.")
    elif audit.verdict == "escalate":
        parts.append(f"Escalated by Auditor: {audit.audit_note}")

    parts.append(f"Domain: {domain} | Status: {final_status.upper()}.")

    return " ".join(parts)
