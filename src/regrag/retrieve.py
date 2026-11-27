"""Retrieval: thin wrapper over the store that returns typed results.

Kept separate from the store so that reranking, query expansion, or a hybrid
lexical+dense pass can slot in here without touching storage or generation.
"""

from __future__ import annotations

from dataclasses import dataclass

from regrag.ingest import Chunk
from regrag.store import VectorStore


@dataclass(frozen=True)
class Retrieved:
    chunk: Chunk
    score: float
    rank: int  # 0-based


class Retriever:
    def __init__(self, store: VectorStore, top_k: int) -> None:
        self.store = store
        self.top_k = top_k

    def retrieve(self, query: str, top_k: int | None = None) -> list[Retrieved]:
        k = top_k or self.top_k
        hits = self.store.search(query, k)
        return [Retrieved(chunk=c, score=s, rank=i) for i, (c, s) in enumerate(hits)]
