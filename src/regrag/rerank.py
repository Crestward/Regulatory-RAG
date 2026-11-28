"""LLM-as-reranker: reorder candidate passages by relevance with the BYO model.

Listwise and cheap — one model call returns a ranking of the candidate indices.
Only available when an LLM provider resolves (not the extractive fallback); the
retriever degrades to the base order if the model errors or returns garbage.
"""

from __future__ import annotations

import re

from regrag.ingest import Chunk

RERANK_SYSTEM = (
    "You are a search reranker. Given a query and numbered passages, return the "
    "passage numbers ordered from MOST to LEAST relevant to the query, as a "
    "comma-separated list. Output only the numbers, e.g. 3,1,0,2."
)


class LLMReranker:
    def __init__(self, provider, max_tokens: int = 128, temperature: float = 0.0):
        self._provider = provider
        self._max_tokens = max_tokens
        self._temperature = temperature

    def rerank(self, query: str, chunks: list[Chunk]) -> list[int]:
        """Return a permutation of range(len(chunks)) — best first."""
        n = len(chunks)
        if n <= 1:
            return list(range(n))
        passages = "\n\n".join(
            f"[{i}] ({c.section_id}) {c.text[:400]}" for i, c in enumerate(chunks)
        )
        user = f"Query: {query}\n\nPassages:\n{passages}\n\nRanked order (numbers only):"
        try:
            from regrag.llm import ProviderError

            text = self._provider.complete(
                RERANK_SYSTEM, user, self._max_tokens, self._temperature
            )
        except Exception:  # ProviderError or anything else -> keep base order
            return list(range(n))

        seen: list[int] = []
        for tok in re.findall(r"\d+", text):
            i = int(tok)
            if 0 <= i < n and i not in seen:
                seen.append(i)
        # Append any indices the model dropped, preserving original order.
        for i in range(n):
            if i not in seen:
                seen.append(i)
        return seen


def build_reranker(config):
    """An LLM reranker if a provider resolves, else None (skip reranking)."""
    from regrag.llm import build_provider

    try:
        provider = build_provider(config)
    except Exception:
        return None
    if provider is None:
        return None
    return LLMReranker(provider, temperature=config.temperature)
