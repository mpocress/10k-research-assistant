"""In-memory vector store backed by numpy cosine similarity."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from openai import OpenAI

from app.config import EMBED_MODEL, FIREWORKS_API_KEY, FIREWORKS_BASE_URL, TOP_K_CHUNKS


def _get_client() -> OpenAI:
    return OpenAI(base_url=FIREWORKS_BASE_URL, api_key=FIREWORKS_API_KEY)


# ------------------------------------------------------------------
# Embedding helpers
# ------------------------------------------------------------------

def embed_texts(texts: list[str], client: OpenAI | None = None) -> np.ndarray:
    """Embed a list of texts via the Fireworks API. Returns (N, D) array."""
    client = client or _get_client()
    all_vecs: list[list[float]] = []
    batch_size = 50

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = client.embeddings.create(model=EMBED_MODEL, input=batch)
        for item in sorted(resp.data, key=lambda x: x.index):
            all_vecs.append(item.embedding)

    return np.array(all_vecs, dtype=np.float32)


def embed_query(text: str, client: OpenAI | None = None) -> np.ndarray:
    """Embed a single query string. Returns (D,) array."""
    client = client or _get_client()
    resp = client.embeddings.create(model=EMBED_MODEL, input=[text])
    return np.array(resp.data[0].embedding, dtype=np.float32)


# ------------------------------------------------------------------
# VectorStore
# ------------------------------------------------------------------

class VectorStore:
    """Minimal in-memory vector store with cosine similarity search."""

    def __init__(self) -> None:
        self.embeddings: np.ndarray | None = None       # shape (N, D), raw
        self._normed: np.ndarray | None = None          # shape (N, D), L2-normalized
        self.chunks: list[dict] = []  # each has: id, text, ticker, fiscal_year, page, source

    @property
    def is_built(self) -> bool:
        return self.embeddings is not None and len(self.chunks) > 0

    # -- build ----------------------------------------------------------

    def _compute_normed(self) -> None:
        norms = np.linalg.norm(self.embeddings, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        self._normed = self.embeddings / norms

    def build(self, chunks: list[dict], client: OpenAI | None = None) -> None:
        """Embed all chunks and store them."""
        self.chunks = chunks
        texts = [c["text"] for c in chunks]

        print(f"  Embedding {len(texts)} chunks (batch size 50) ...")
        self.embeddings = embed_texts(texts, client=client)
        self._compute_normed()
        print(f"  Done. Embedding matrix shape: {self.embeddings.shape}")

    # -- search ---------------------------------------------------------

    def search(
        self,
        query: str,
        ticker: str | None = None,
        fiscal_year: str | None = None,
        top_k: int = TOP_K_CHUNKS,
        client: OpenAI | None = None,
    ) -> list[dict]:
        """Return the top-k most similar chunks to the query."""
        if not self.is_built:
            return []

        q_vec = embed_query(query, client=client)

        q_norm = q_vec / (np.linalg.norm(q_vec) or 1)
        scores = self._normed @ q_norm  # shape (N,)

        # metadata filter
        if ticker or fiscal_year:
            mask = np.ones(len(self.chunks), dtype=bool)
            for i, c in enumerate(self.chunks):
                if ticker and c["ticker"] != ticker:
                    mask[i] = False
                if fiscal_year and c["fiscal_year"] != fiscal_year:
                    mask[i] = False
            scores = np.where(mask, scores, -1.0)

        top_idx = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_idx:
            if scores[idx] <= 0:
                continue
            results.append({
                "text": self.chunks[idx]["text"],
                "ticker": self.chunks[idx]["ticker"],
                "fiscal_year": self.chunks[idx]["fiscal_year"],
                "page": self.chunks[idx]["page"],
                "source": self.chunks[idx]["source"],
                "score": float(scores[idx]),
            })
        return results

    # -- persistence ----------------------------------------------------

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "embeddings.npy", self.embeddings)
        with open(directory / "chunks.json", "w") as f:
            json.dump(self.chunks, f)
        print(f"  Saved index ({len(self.chunks)} chunks) to {directory}")

    def load(self, directory: Path) -> None:
        directory = Path(directory)
        self.embeddings = np.load(directory / "embeddings.npy")
        with open(directory / "chunks.json") as f:
            self.chunks = json.load(f)
        self._compute_normed()
        print(f"  Loaded index ({len(self.chunks)} chunks, dim={self.embeddings.shape[1]})")
