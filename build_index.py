"""Build the PDF vector index. Run once before starting the server.

Usage:
    python build_index.py
"""

from app.config import INDEX_DIR, PDF_DIR
from app.pdf_index import build_chunks_from_pdfs
from app.vector_store import VectorStore


def main() -> None:
    print("Step 1/2: Extracting and chunking PDFs ...")
    chunks = build_chunks_from_pdfs(PDF_DIR)

    print(f"\nStep 2/2: Embedding {len(chunks)} chunks via Fireworks API ...")
    store = VectorStore()
    store.build(chunks)
    store.save(INDEX_DIR)

    print(f"\nIndex built successfully at {INDEX_DIR}")


if __name__ == "__main__":
    main()
