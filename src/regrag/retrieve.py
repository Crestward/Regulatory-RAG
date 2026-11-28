"""Retrieval strategies.

All retrievers share one interface — `retrieve(query, top_k) -> [Retrieved]` —
so the pipeline, evals, and a reranker can treat them interchangeably:

- `DenseRetriever`   — embed + cosine via the vector store (tfidf / local / openai).
- `BM25Retriever`    — Okapi BM25 lexical ranking (pure numpy, no deps).
- `HybridRetriever`  — Reciprocal Rank Fusion over several retrievers (scale-free).
- `RerankRetriever`  — fetch a wide set, then reorder with an LLM reranker.

`build_retriever(config, store)` picks one from config.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from regrag.embeddings import tokenize
from regrag.ingest import Chunk
from regrag.store import VectorStore


@dataclass(frozen=True)
class Retrieved:
    chunk: Chunk
    score: float
    rank: int  # 0-based


class DenseRetriever:
    """Embedding cosine search via the vector store (the default backend)."""

    def __init__(self, store: VectorStore, top_k: int) -> None:
        self.store = store
        self.top_k = top_k

    def retrieve(self, query: str, top_k: int | None = None) -> list[Retrieved]:
        k = top_k or self.top_k
        hits = self.store.search(query, k)
        return [Retrieved(chunk=c, score=s, rank=i) for i, (c, s) in enumerate(hits)]


# Back-compat alias (was the only retriever before Phase 5).
Retriever = DenseRetriever


class BM25Retriever:
    """Okapi BM25 — a strong lexical ranker, often better than TF-IDF cosine.

    Document term stats are precomputed; query scoring is on the fly. Pure numpy,
    no dependency."""

    def __init__(self, chunks: list[Chunk], top_k: int, k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.top_k = top_k
        self.k1 = k1
        self.b = b
        tokenized = [tokenize(c.text) for c in chunks]
        self.doc_len = np.array([len(t) for t in tokenized], dtype=float)
        self.avgdl = float(self.doc_len.mean()) if len(chunks) else 0.0
        self.tf: list[dict[str, int]] = []
        df: dict[str, int] = {}
        for toks in tokenized:
            counts: dict[str, int] = {}
            for t in toks:
                counts[t] = counts.get(t, 0) + 1
            self.tf.append(counts)
            for t in counts:
                df[t] = df.get(t, 0) + 1
        n = max(len(chunks), 1)
        self.idf = {t: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for t, freq in df.items()}

    def retrieve(self, query: str, top_k: int | None = None) -> list[Retrieved]:
        k = top_k or self.top_k
        q = tokenize(query)
        scores = np.zeros(len(self.chunks))
        for i, counts in enumerate(self.tf):
            dl = self.doc_len[i]
            denom_norm = self.k1 * (1 - self.b + self.b * dl / self.avgdl) if self.avgdl else self.k1
            s = 0.0
            for t in q:
                f = counts.get(t)
                if f:
                    s += self.idf.get(t, 0.0) * (f * (self.k1 + 1)) / (f + denom_norm)
            scores[i] = s
        idx = np.argsort(-scores)[:k]
        return [Retrieved(self.chunks[i], float(scores[i]), r) for r, i in enumerate(idx)]


class HybridRetriever:
    """Reciprocal Rank Fusion of several retrievers.

    RRF combines by *rank*, not raw score, so it's robust to the different score
    scales of cosine vs BM25: score(d) = Σ_r 1 / (rrf_k + rank_r(d))."""

    def __init__(self, retrievers: list, top_k: int, rrf_k: int = 60, fetch_k: int = 20):
        self.retrievers = retrievers
        self.top_k = top_k
        self.rrf_k = rrf_k
        self.fetch_k = fetch_k

    def retrieve(self, query: str, top_k: int | None = None) -> list[Retrieved]:
        k = top_k or self.top_k
        scores: dict[str, float] = {}
        ref: dict[str, Chunk] = {}
        for r in self.retrievers:
            for h in r.retrieve(query, self.fetch_k):
                cid = h.chunk.chunk_id
                ref[cid] = h.chunk
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (self.rrf_k + h.rank)
        ranked = sorted(scores.items(), key=lambda x: -x[1])[:k]
        return [Retrieved(ref[cid], sc, i) for i, (cid, sc) in enumerate(ranked)]


class RerankRetriever:
    """Fetch a wide candidate set with a base retriever, then reorder the top
    `fetch_k` with an LLM reranker (see `regrag.rerank`). Falls back to the base
    order if the reranker errors."""

    def __init__(self, base, reranker, top_k: int, fetch_k: int = 20):
        self.base = base
        self.reranker = reranker
        self.top_k = top_k
        self.fetch_k = fetch_k

    def retrieve(self, query: str, top_k: int | None = None) -> list[Retrieved]:
        k = top_k or self.top_k
        candidates = self.base.retrieve(query, self.fetch_k)
        order = self.reranker.rerank(query, [c.chunk for c in candidates])
        reranked = [candidates[i] for i in order][:k]
        return [Retrieved(r.chunk, r.score, i) for i, r in enumerate(reranked)]


def build_retriever(config, store: VectorStore):
    """Pick a retriever from config: dense | bm25 | hybrid, optionally reranked."""
    dense = DenseRetriever(store, config.top_k)
    mode = getattr(config, "retriever", "dense")
    if mode == "dense":
        base = dense
    elif mode == "bm25":
        base = BM25Retriever(store.chunks, config.top_k)
    elif mode == "hybrid":
        base = HybridRetriever([dense, BM25Retriever(store.chunks, config.top_k)], config.top_k)
    else:
        raise ValueError(f"Unknown retriever {mode!r}; expected dense | bm25 | hybrid.")

    if getattr(config, "rerank", False):
        from regrag.rerank import build_reranker

        reranker = build_reranker(config)
        if reranker is not None:
            base = RerankRetriever(base, reranker, config.top_k, config.rerank_fetch_k)
    return base
