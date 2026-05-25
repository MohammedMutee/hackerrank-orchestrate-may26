"""
build_index.py — One-time corpus indexer.

Run this script ONCE before running main.py:
    python build_index.py

Reads all .md files from data/, chunks them by markdown headers,
embeds them with sentence-transformers, and saves:
  - code/indexes/corpus.faiss   (FAISS flat inner-product index)
  - code/indexes/chunks.pkl     (list of CorpusChunk objects)
  - code/indexes/bm25.pkl       (BM25Okapi index)
  - code/indexes/metadata.json  (human-readable chunk manifest)
"""
import sys
import time
from pathlib import Path

# Make sure code/ is on sys.path
sys.path.insert(0, str(Path(__file__).parent))

from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TimeElapsedColumn

from config import INDEX_DIR, DATA_DIR
from retrieval import CorpusIndexer

console = Console()


def main():
    console.print(Panel.fit(
        "[bold cyan]Sentinel Corpus Indexer[/bold cyan]\n"
        "[dim]Building FAISS + BM25 hybrid search indexes[/dim]",
        border_style="cyan",
    ))

    # Check data directory exists
    if not DATA_DIR.exists():
        console.print(f"[bold red]ERROR:[/bold red] Data directory not found: {DATA_DIR}")
        sys.exit(1)

    indexer = CorpusIndexer()

    # Load all chunks
    console.print("\n[yellow]Step 1/3[/yellow] Loading and chunking corpus…")
    t0 = time.time()
    chunks = indexer.load_all_chunks()
    t1 = time.time()
    console.print(f"  → [green]{len(chunks)} chunks[/green] loaded in {t1-t0:.1f}s")

    if not chunks:
        console.print("[bold red]No chunks found. Check data/ directory.[/bold red]")
        sys.exit(1)

    # Domain breakdown
    from collections import Counter
    domain_counts = Counter(c.domain for c in chunks)
    for domain, count in sorted(domain_counts.items()):
        console.print(f"     {domain:15s}: {count} chunks")

    # Build and save indexes
    console.print("\n[yellow]Step 2/3[/yellow] Building embeddings + FAISS + BM25…")
    console.print("  [dim](This may take 3-8 minutes depending on hardware)[/dim]")
    t2 = time.time()
    indexer.build_and_save(chunks)
    t3 = time.time()
    console.print(f"  → Indexes built in {t3-t2:.1f}s")

    # Verify
    console.print("\n[yellow]Step 3/3[/yellow] Verifying index files…")
    required = ["corpus.faiss", "chunks.pkl", "bm25.pkl", "metadata.json", "embeddings.npy"]
    all_ok = True
    for fname in required:
        fpath = INDEX_DIR / fname
        if fpath.exists():
            size_mb = fpath.stat().st_size / (1024 * 1024)
            console.print(f"  ✅ {fname:25s} ({size_mb:.1f} MB)")
        else:
            console.print(f"  ❌ {fname} — MISSING")
            all_ok = False

    if all_ok:
        console.print(Panel.fit(
            f"[bold green]✅ Index build complete![/bold green]\n"
            f"[dim]{len(chunks)} chunks indexed • Run [cyan]python main.py[/cyan] to process tickets[/dim]",
            border_style="green",
        ))
    else:
        console.print("[bold red]Some index files are missing. Re-run this script.[/bold red]")
        sys.exit(1)


if __name__ == "__main__":
    main()
