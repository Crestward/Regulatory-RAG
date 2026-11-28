"""Tests for BM25, hybrid RRF fusion, and the LLM reranker (offline)."""

from __future__ import annotations

from pathlib import Path

from regrag.config import Config
from regrag.corpus import load_documents
from regrag.ingest import chunk_documents
from regrag.rerank import LLMReranker
from regrag.retrieve import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RerankRetriever,
    build_retriever,
)
from regrag.store import VectorStore
from regrag.embeddings import build_embedder

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "fca_sample"


def _chunks_and_store():
    docs = load_documents(FIXTURE)
    chunks = chunk_documents(docs, 500, 100)
    store = VectorStore.build(chunks, build_embedder("tfidf"))
    return chunks, store


def test_bm25_finds_gold_section():
    chunks, _ = _chunks_and_store()
    bm25 = BM25Retriever(chunks, top_k=5)
    ids = [r.chunk.section_id for r in bm25.retrieve("client money segregation", 5)]
    assert "CASS 7.11" in ids


def test_hybrid_fuses_both_retrievers():
    chunks, store = _chunks_and_store()
    hybrid = HybridRetriever([DenseRetriever(store, 5), BM25Retriever(chunks, 5)], top_k=5)
    hits = hybrid.retrieve("What are the Principles for Businesses?", 5)
    assert hits and hits[0].rank == 0
    assert "PRIN 2.1" in [h.chunk.section_id for h in hits]


def test_build_retriever_modes():
    cfg = Config(corpus_dir=FIXTURE)
    _, store = _chunks_and_store()
    from regrag.retrieve import DenseRetriever, HybridRetriever
    assert isinstance(build_retriever(Config(retriever="dense"), store), DenseRetriever)
    assert isinstance(build_retriever(Config(retriever="hybrid"), store), HybridRetriever)


class _FakeProvider:
    name = "fake"

    def __init__(self, reply):
        self._reply = reply

    def complete(self, system, user, max_tokens, temperature):
        return self._reply


def test_llm_reranker_parses_and_reorders():
    chunks, _ = _chunks_and_store()
    cands = chunks[:3]
    reranker = LLMReranker(_FakeProvider("2,0,1"))
    assert reranker.rerank("q", cands) == [2, 0, 1]


def test_llm_reranker_backfills_missing_indices():
    chunks, _ = _chunks_and_store()
    cands = chunks[:3]
    reranker = LLMReranker(_FakeProvider("1"))  # model only returned one index
    assert sorted(reranker.rerank("q", cands)) == [0, 1, 2]
    assert reranker.rerank("q", cands)[0] == 1


def test_rerank_retriever_applies_order():
    chunks, store = _chunks_and_store()
    base = DenseRetriever(store, 5)
    # Reranker that reverses the candidate order.
    class _Rev:
        def rerank(self, query, cs):
            return list(range(len(cs)))[::-1]
    rr = RerankRetriever(base, _Rev(), top_k=3, fetch_k=5)
    base_ids = [h.chunk.chunk_id for h in base.retrieve("client money", 5)]
    rr_ids = [h.chunk.chunk_id for h in rr.retrieve("client money", 3)]
    assert rr_ids == base_ids[:5][::-1][:3]
