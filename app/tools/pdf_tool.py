"""PDF retrieval tool: searches 10-K filings via vector similarity."""

from __future__ import annotations

from app.config import TOP_K_CHUNKS
from app.vector_store import VectorStore

# Module-level store; initialised once by the server / build_index script.
_store: VectorStore | None = None


def init_pdf_tool(store: VectorStore) -> None:
    """Point this module at an already-loaded VectorStore."""
    global _store
    _store = store


def pdf_tool(
    query: str,
    ticker: str | None = None,
    fiscal_year: str | None = None,
    top_k: int = TOP_K_CHUNKS,
) -> str:
    """Search the 10-K filings and return relevant passages as text.

    This is the function the agent calls.  It returns a formatted
    string of the top-k matching passages with source citations.
    """
    if _store is None or not _store.is_built:
        return "ERROR: PDF index not loaded. Run build_index.py first."

    results = _store.search(
        query=query,
        ticker=ticker,
        fiscal_year=fiscal_year,
        top_k=top_k,
    )

    if not results:
        return "No relevant passages found."

    sections: list[str] = []
    for i, r in enumerate(results, 1):
        header = f"[{i}] {r['source']} — page {r['page']} (score {r['score']:.3f})"
        sections.append(f"{header}\n{r['text']}")

    return "\n\n---\n\n".join(sections)
