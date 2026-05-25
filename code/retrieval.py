"""
retrieval.py — THE LIBRARIAN agent.

Implements a hybrid search combining:
  1. Dense (FAISS) — sentence-transformer embeddings for semantic meaning.
  2. Sparse (BM25) — keyword frequency for exact terms, error codes, phone numbers.
  3. Reciprocal Rank Fusion (RRF) — proven ensemble strategy to merge both lists.

The corpus is split into semantic chunks using markdown header boundaries,
and every chunk is tagged with domain + category metadata for filtered search.

Two entry points:
  - `CorpusIndexer.build_and_save()` — run once to create indexes.
  - `HybridRetriever.search(query, domain)` — called per ticket.
"""
import os
import re
import json
import pickle
from pathlib import Path
from typing import Optional

import numpy as np

from config import (
    DATA_DIR,
    INDEX_DIR,
    EMBED_MODEL,
    EMBED_BATCH_SIZE,
    TOP_K_FAISS,
    TOP_K_BM25,
    TOP_K_FINAL,
    RRF_K,
    CHUNK_MAX_TOKENS,
    DOMAIN_DATA_PATHS,
    DOMAINS,
)
from models import CorpusChunk, RetrievalResult


# ── Lazy imports (heavy libraries) ────────────────────────────────────────

def _get_faiss():
    import faiss
    return faiss


def _get_st():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer


def _get_bm25():
    from rank_bm25 import BM25Okapi
    return BM25Okapi


# ── Markdown chunking ──────────────────────────────────────────────────────

_HEADER_RE = re.compile(r"^(#{1,4})\s+(.+)$", re.MULTILINE)


def _split_by_headers(text: str, source_file: str, domain: str, category: str) -> list[CorpusChunk]:
    """
    Split a markdown document into chunks at heading boundaries.
    Each chunk carries its heading as prefix context.
    Falls back to fixed-size splitting if no headers found.
    """
    chunks: list[CorpusChunk] = []
    
    # Strip YAML front-matter
    if text.startswith("---"):
        end = text.find("---", 3)
        if end != -1:
            text = text[end + 3:].strip()

    # Find header positions
    header_positions = [(m.start(), m.group(0)) for m in _HEADER_RE.finditer(text)]

    if not header_positions:
        # Fallback: fixed-size windows (~400 tokens ≈ 1600 chars)
        window = CHUNK_MAX_TOKENS * 4
        for i, start in enumerate(range(0, len(text), window)):
            segment = text[start:start + window].strip()
            if segment:
                chunks.append(CorpusChunk(
                    chunk_id    = f"{source_file}::chunk{i}",
                    domain      = domain,
                    category    = category,
                    source_file = source_file,
                    text        = segment,
                ))
        return chunks

    # Split by header boundaries
    for idx, (pos, header) in enumerate(header_positions):
        end = header_positions[idx + 1][0] if idx + 1 < len(header_positions) else len(text)
        body = text[pos:end].strip()
        if len(body) < 20:
            continue

        # Sub-split if segment too long (>~1600 chars)
        max_chars = CHUNK_MAX_TOKENS * 4
        if len(body) <= max_chars:
            chunks.append(CorpusChunk(
                chunk_id    = f"{source_file}::{pos}",
                domain      = domain,
                category    = category,
                source_file = source_file,
                text        = body,
            ))
        else:
            # Hard split long sections
            for si, start in enumerate(range(0, len(body), max_chars)):
                seg = body[start:start + max_chars].strip()
                if seg:
                    chunks.append(CorpusChunk(
                        chunk_id    = f"{source_file}::{pos}_{si}",
                        domain      = domain,
                        category    = category,
                        source_file = source_file,
                        text        = seg,
                    ))

    return chunks


def _infer_category(path: Path, domain: str) -> str:
    """Infer category from the file path relative to domain root."""
    domain_root = DOMAIN_DATA_PATHS[domain]
    try:
        rel = path.relative_to(domain_root)
        parts = rel.parts
        return parts[0] if len(parts) > 1 else "general"
    except ValueError:
        return "general"


# ── Corpus indexer ─────────────────────────────────────────────────────────

class CorpusIndexer:
    """
    Builds and persists the FAISS + BM25 index from the corpus.
    Run once with `python build_index.py`.
    """

    def __init__(self):
        INDEX_DIR.mkdir(parents=True, exist_ok=True)

    def load_all_chunks(self) -> list[CorpusChunk]:
        """Walk all domain data directories and return all chunks."""
        all_chunks: list[CorpusChunk] = []
        for domain in DOMAINS:
            domain_path = DOMAIN_DATA_PATHS[domain]
            if not domain_path.exists():
                print(f"  [WARN] Domain path missing: {domain_path}")
                continue
            md_files = list(domain_path.rglob("*.md"))
            print(f"  [{domain.upper()}] Found {len(md_files)} markdown files")
            for md_file in md_files:
                try:
                    text     = md_file.read_text(encoding="utf-8", errors="ignore")
                    category = _infer_category(md_file, domain)
                    src_str  = str(md_file.relative_to(DATA_DIR))
                    chunks   = _split_by_headers(text, src_str, domain, category)
                    all_chunks.extend(chunks)
                except Exception as e:
                    print(f"  [WARN] Could not read {md_file}: {e}")
        return all_chunks

    def build_and_save(self, chunks: list[CorpusChunk]) -> None:
        """
        1. Embed all chunks with sentence-transformers.
        2. Build a FAISS IndexFlatIP (inner product = cosine after L2-norm).
        3. Build a BM25 index.
        4. Persist everything to INDEX_DIR.
        """
        import faiss
        from sentence_transformers import SentenceTransformer
        from rank_bm25 import BM25Okapi

        print(f"\n  Building indexes for {len(chunks)} chunks...")

        # ── Embeddings ──
        model = SentenceTransformer(EMBED_MODEL)
        texts = [c.text for c in chunks]

        print(f"  Embedding {len(texts)} chunks (batch={EMBED_BATCH_SIZE})...")
        embeddings = model.encode(
            texts,
            batch_size=EMBED_BATCH_SIZE,
            show_progress_bar=True,
            normalize_embeddings=True,   # Pre-normalise → cosine = inner product
        )
        embeddings = np.array(embeddings, dtype="float32")

        # ── FAISS ──
        dim   = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)   # Inner product on L2-normalised = cosine
        index.add(embeddings)

        # ── BM25 ──
        tokenised = [re.findall(r'\w+', t.lower()) for t in texts]
        bm25      = BM25Okapi(tokenised)

        # ── Persist ──
        faiss.write_index(index, str(INDEX_DIR / "corpus.faiss"))
        # Also save embeddings as numpy array for filtered subset search
        np.save(str(INDEX_DIR / "embeddings.npy"), embeddings)
        with open(INDEX_DIR / "chunks.pkl", "wb") as f:
            pickle.dump(chunks, f)
        with open(INDEX_DIR / "bm25.pkl", "wb") as f:
            pickle.dump(bm25, f)
        # Also save metadata as JSON for inspection
        meta = [{"chunk_id": c.chunk_id, "domain": c.domain,
                 "category": c.category, "source": c.source_file} for c in chunks]
        (INDEX_DIR / "metadata.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )

        print(f"  Indexes saved to {INDEX_DIR}/")


# ── Hybrid retriever ───────────────────────────────────────────────────────

class HybridRetriever:
    """
    THE LIBRARIAN — searches the corpus using hybrid FAISS + BM25.

    Loads indexes lazily on first call.
    """

    def __init__(self):
        self._faiss_index  = None
        self._embeddings:  np.ndarray | None = None  # Full matrix for filtered search
        self._chunks:  list[CorpusChunk] = []
        self._bm25     = None
        self._model    = None
        self._loaded   = False

    def _load(self):
        if self._loaded:
            return

        import faiss
        from sentence_transformers import SentenceTransformer
        from rank_bm25 import BM25Okapi

        faiss_path  = INDEX_DIR / "corpus.faiss"
        emb_path    = INDEX_DIR / "embeddings.npy"
        chunks_path = INDEX_DIR / "chunks.pkl"
        bm25_path   = INDEX_DIR / "bm25.pkl"

        if not all(p.exists() for p in [faiss_path, chunks_path, bm25_path]):
            raise FileNotFoundError(
                f"Indexes not found in {INDEX_DIR}. Run `python build_index.py` first."
            )

        self._faiss_index = faiss.read_index(str(faiss_path))
        # Load pre-saved embeddings for filtered subset search
        if emb_path.exists():
            self._embeddings = np.load(str(emb_path))
        with open(chunks_path, "rb") as f:
            self._chunks = pickle.load(f)
        with open(bm25_path, "rb") as f:
            self._bm25 = pickle.load(f)
        self._model   = SentenceTransformer(EMBED_MODEL)
        self._loaded  = True

    def _rrf_fuse(
        self,
        faiss_hits: list[tuple[int, float]],   # (global_idx, score)
        bm25_hits:  list[tuple[int, float]],
    ) -> list[tuple[int, float]]:
        """
        Reciprocal Rank Fusion.
        rrf_score(d) = sum_over_ranklists(1 / (k + rank_of_d))
        Returns sorted list of (idx, rrf_score) descending.
        """
        scores: dict[int, float] = {}

        for rank, (idx, _) in enumerate(faiss_hits):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)

        for rank, (idx, _) in enumerate(bm25_hits):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)

        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    def search(
        self,
        query: str,
        domain_filter: Optional[str] = None,
        k: int = TOP_K_FINAL,
    ) -> RetrievalResult:
        """
        Hybrid search: FAISS (dense) + BM25 (sparse) → RRF fusion.

        Args:
            query:         The ticket text to search for.
            domain_filter: If set, restrict to chunks from this domain.
            k:             Number of final chunks to return.

        Returns:
            RetrievalResult with top-k CorpusChunks (scored).
        """
        self._load()

        # ── Build candidate pool (optionally domain-filtered) ──────────
        if domain_filter and domain_filter != "unknown":
            candidate_indices = [
                i for i, c in enumerate(self._chunks)
                if c.domain == domain_filter
            ]
        else:
            candidate_indices = list(range(len(self._chunks)))

        if not candidate_indices:
            return RetrievalResult(query=query, domain_used=domain_filter or "all", chunks=[])

        # ── FAISS dense search ──────────────────────────────────────────
        q_embed = self._model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        ).astype("float32")

        n_faiss = min(TOP_K_FAISS, len(candidate_indices))
        if domain_filter and domain_filter != "unknown" and self._embeddings is not None:
            # Use pre-saved numpy matrix for domain-filtered cosine similarity
            import faiss as _faiss
            candidate_arr  = np.array(candidate_indices)
            subset_embs    = self._embeddings[candidate_arr].astype("float32")
            tmp_idx = _faiss.IndexFlatIP(subset_embs.shape[1])
            tmp_idx.add(subset_embs)
            dists, local_idxs = tmp_idx.search(q_embed, n_faiss)
            # Map local (subset) indexes back to global corpus indexes
            faiss_hits = [
                (int(candidate_indices[li]), float(d))
                for li, d in zip(local_idxs[0], dists[0])
                if li < len(candidate_indices)
            ]
        else:
            # Full corpus search (no filter or no embeddings file)
            dists, idxs = self._faiss_index.search(q_embed, n_faiss)
            faiss_hits  = [(int(i), float(d)) for i, d in zip(idxs[0], dists[0]) if i >= 0]

        # ── BM25 sparse search ─────────────────────────────────────────
        query_tokens = re.findall(r'\w+', query.lower())
        # Get BM25 scores for all docs, then filter to candidates
        all_bm25_scores = self._bm25.get_scores(query_tokens)
        candidate_bm25  = [(i, all_bm25_scores[i]) for i in candidate_indices]
        candidate_bm25.sort(key=lambda x: x[1], reverse=True)
        bm25_hits = candidate_bm25[:TOP_K_BM25]

        # ── Reciprocal Rank Fusion ─────────────────────────────────────
        fused = self._rrf_fuse(faiss_hits, bm25_hits)[:k]

        # ── Build result chunks with scores ────────────────────────────
        faiss_map = {idx: score for idx, score in faiss_hits}
        bm25_map  = {idx: score for idx, score in bm25_hits}

        result_chunks = []
        for global_idx, rrf_score in fused:
            chunk = self._chunks[global_idx].model_copy(deep=True)
            chunk.faiss_score = faiss_map.get(global_idx, 0.0)
            chunk.bm25_score  = bm25_map.get(global_idx, 0.0)
            chunk.rrf_score   = rrf_score
            result_chunks.append(chunk)

        return RetrievalResult(
            query       = query,
            domain_used = domain_filter or "all",
            chunks      = result_chunks,
            total_faiss = len(faiss_hits),
            total_bm25  = len(bm25_hits),
        )
