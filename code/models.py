"""
models.py — Pydantic data models for Sentinel agent.
All inter-agent data contracts are typed here.
"""
from pydantic import BaseModel, Field
from typing import Optional


class TicketInput(BaseModel):
    """Raw input row from support_tickets.csv"""
    row_id:  int
    issue:   str
    subject: str = ""
    company: str = ""  # "HackerRank", "Claude", "Visa", or "None" / ""


class SensitivityResult(BaseModel):
    """Output from BOUNCER agent"""
    detected_domain:       str           # "hackerrank" | "claude" | "visa" | "unknown"
    domain_confidence:     float         # 0.0 - 1.0
    is_malicious:          bool
    escalate_immediately:  bool
    escalation_reason:     str = ""
    triggers_hit:          list[str] = Field(default_factory=list)
    sensitivity_score:     float = 0.0   # 0.0 (safe) - 1.0 (escalate)


class CorpusChunk(BaseModel):
    """A single chunk from the corpus with metadata"""
    chunk_id:    str
    domain:      str              # "hackerrank" | "claude" | "visa"
    category:    str              # sub-folder category
    source_file: str              # relative path to source .md
    text:        str              # raw text content
    faiss_score: float = 0.0      # cosine similarity score from FAISS
    bm25_score:  float = 0.0      # BM25 score
    rrf_score:   float = 0.0      # Reciprocal Rank Fusion score


class RetrievalResult(BaseModel):
    """Output from LIBRARIAN agent"""
    query:        str
    domain_used:  str
    chunks:       list[CorpusChunk]
    total_faiss:  int = 0
    total_bm25:   int = 0


class DraftResult(BaseModel):
    """Output from SPOKESPERSON agent"""
    scratchpad:       str   # CoT reasoning (internal, not user-facing)
    response:         str   # User-facing reply
    product_area:     str
    request_type:     str   # "product_issue"|"feature_request"|"bug"|"invalid"
    suggested_status: str   # "replied" | "escalated"
    confidence:       float = 1.0


class AuditResult(BaseModel):
    """Output from AUDITOR agent"""
    passed:          bool
    flagged_claims:  list[str] = Field(default_factory=list)
    verdict:         str    # "clean" | "rewrite" | "escalate"
    audit_note:      str = ""


class AgentOutput(BaseModel):
    """Final output row for output.csv"""
    row_id:        int
    status:        str   # "replied" | "escalated"
    product_area:  str
    response:      str
    justification: str
    request_type:  str

    # Rich metadata (for logging, not in CSV)
    domain:             str = ""
    sensitivity_result: Optional[SensitivityResult] = None
    retrieval_result:   Optional[RetrievalResult]   = None
    audit_result:       Optional[AuditResult]       = None
    processing_ms:      int = 0
