"""A small, hand-rolled vector store: in-memory cosine search with disk persistence.

For a corpus this size a brute-force matrix multiply is both fastest and fully
auditable — there is no approximate-index behaviour to explain away when the
eval numbers are scrutinised. Swapping in FAISS/pgvector later is a drop-in
replacement behind `search()`.

Persistence is deterministic: we save the document matrix plus the chunk
records. On load we rebuild the embedder by name and re-fit it on the stored
chunk texts, which reproduces the exact query-time vectoriser (for tfidf) or
re-instantiates the model (for dense backends) — so the saved matrix always
matches what queries are scored against.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from regrag.embeddings import Embedder, build_embedder
from regrag.ingest import Chunk

_MATRIX_FILE = "matrix.npz"
_CHUNKS_FILE = "chunks.json"
_META_FILE = "store_meta.json"


class VectorStore:
    def __init__(self, chunks: list[Chunk], matrix: np.ndarray, embedder: Embedder) -> None:
        if len(chunks) != matrix.shape[0]:
            raise ValueError("chunks and matrix rows must line up")
        self.chunks = chunks
        self.matrix = matrix
        self.embedder = embedder

    # --- construction ---------------------------------------------------

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> "VectorStore":
        texts = [c.text for c in chunks]
        embedder.fit(texts)
        matrix = embedder.encode(texts)
        return cls(chunks, matrix, embedder)

    # --- search ---------------------------------------------------------

    def search(self, query: str, top_k: int) -> list[tuple[Chunk, float]]:
        """Return the top_k (chunk, cosine_score) pairs, highest score first."""
        q = self.embedder.encode([query])[0]
        scores = self.matrix @ q  # rows are L2-normalised -> cosine similarity
        k = min(top_k, len(self.chunks))
        # argpartition for the top-k, then sort just those.
        top_idx = np.argpartition(-scores, k - 1)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]
        return [(self.chunks[i], float(scores[i])) for i in top_idx]

    # --- persistence ----------------------------------------------------

    def save(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(index_dir / _MATRIX_FILE, matrix=self.matrix)
        (index_dir / _CHUNKS_FILE).write_text(
            json.dumps([asdict(c) for c in self.chunks], indent=2), encoding="utf-8"
        )
        (index_dir / _META_FILE).write_text(
            json.dumps({"embedder": self.embedder.name}, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, index_dir: Path, embedder: Embedder | None = None) -> "VectorStore":
        meta = json.loads((index_dir / _META_FILE).read_text(encoding="utf-8"))
        chunk_dicts = json.loads((index_dir / _CHUNKS_FILE).read_text(encoding="utf-8"))
        chunks = [Chunk(**d) for d in chunk_dicts]
        matrix = np.load(index_dir / _MATRIX_FILE)["matrix"]
        # A caller (e.g. load_pipeline) may pass a config-built embedder; otherwise
        # reconstruct by name (works for backends that need no extra settings).
        if embedder is None:
            embedder = build_embedder(meta["embedder"])
        embedder.fit([c.text for c in chunks])  # reproduce the query-time vectoriser
        return cls(chunks, matrix, embedder)

    @staticmethod
    def exists(index_dir: Path) -> bool:
        return all((index_dir / f).exists() for f in (_MATRIX_FILE, _CHUNKS_FILE, _META_FILE))
