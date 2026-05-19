"""PDF text extraction, chunking, and vector index for 10-K filings."""

from __future__ import annotations

import re
from pathlib import Path

import fitz  # pymupdf

from app.config import CHUNK_OVERLAP, CHUNK_SIZE, PDF_DIR


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------

def extract_pages(pdf_path: Path) -> list[dict]:
    """Extract text from every page of a PDF.

    Returns a list of {"page": int, "text": str}.
    """
    doc = fitz.open(pdf_path)
    pages = []
    for page_num in range(doc.page_count):
        text = doc.load_page(page_num).get_text("text")
        text = _clean(text)
        if len(text.strip()) >= 40:
            pages.append({"page": page_num + 1, "text": text})
    doc.close()
    return pages


def _clean(text: str) -> str:
    """Collapse excessive whitespace."""
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_pages(
    pages: list[dict],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """Split page texts into overlapping chunks.

    Returns a list of {"text": str, "page": int} dicts.
    Each chunk has roughly *chunk_size* characters, with breaks at
    paragraph or sentence boundaries when possible.
    """
    chunks: list[dict] = []
    for page in pages:
        text = page["text"]
        if len(text) <= chunk_size:
            chunks.append({"text": text, "page": page["page"]})
            continue

        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))

            # Try to snap to a paragraph or sentence boundary.
            if end < len(text):
                bp = text.rfind("\n\n", start + chunk_size // 2, end + 100)
                if bp == -1:
                    bp = text.rfind(". ", start + chunk_size // 2, end + 100)
                if bp > start:
                    end = bp + 1

            segment = text[start:end].strip()
            if segment:
                chunks.append({"text": segment, "page": page["page"]})

            next_start = end - overlap
            if next_start <= start:
                next_start = end
            start = next_start

    return chunks


# ---------------------------------------------------------------------------
# Build chunk metadata from all PDFs
# ---------------------------------------------------------------------------

def parse_pdf_filename(filename: str) -> dict:
    """Extract ticker and fiscal year from filenames like AAPL_FY2025_10-K.pdf."""
    stem = Path(filename).stem  # AAPL_FY2025_10-K
    parts = stem.split("_")
    return {"ticker": parts[0], "fiscal_year": parts[1]}


def build_chunks_from_pdfs(pdf_dir: Path | None = None) -> list[dict]:
    """Process all PDFs and return a flat list of chunk dicts.

    Each dict has: id, text, ticker, fiscal_year, page, source.
    """
    pdf_dir = Path(pdf_dir or PDF_DIR)
    all_chunks: list[dict] = []

    for pdf_file in sorted(pdf_dir.glob("*.pdf")):
        meta = parse_pdf_filename(pdf_file.name)
        print(f"  Extracting {pdf_file.name} ...", end=" ", flush=True)
        pages = extract_pages(pdf_file)
        chunks = chunk_pages(pages)
        print(f"{len(pages)} pages -> {len(chunks)} chunks")

        for idx, chunk in enumerate(chunks):
            all_chunks.append(
                {
                    "id": f"{meta['ticker']}_{meta['fiscal_year']}_p{chunk['page']}_c{idx}",
                    "text": chunk["text"],
                    "ticker": meta["ticker"],
                    "fiscal_year": meta["fiscal_year"],
                    "page": chunk["page"],
                    "source": pdf_file.name,
                }
            )

    return all_chunks
