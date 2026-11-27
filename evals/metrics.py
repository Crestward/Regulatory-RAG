"""Metric primitives and bootstrap confidence intervals.

The whole point of scoring retrieval separately from answers is that they fail
for different reasons — a low recall@k is a retriever/chunking problem, a low
groundedness with high recall is a generation problem. Keeping the primitives
here (rather than inline in the harness) makes each one unit-testable.

Bootstrap CIs matter because these eval sets are small: a point estimate like
"0.80 recall" over 10 questions is noisy, and a 95% interval is the honest way
to report it. See `bootstrap_ci`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# --- retrieval metrics (per query) --------------------------------------

def recall_at_k(gold: list[str], retrieved_ids: list[str], k: int) -> float:
    if not gold:
        return 0.0
    top = set(retrieved_ids[:k])
    return sum(1 for g in gold if g in top) / len(gold)


def hit_at_k(gold: list[str], retrieved_ids: list[str], k: int) -> float:
    top = set(retrieved_ids[:k])
    return 1.0 if any(g in top for g in gold) else 0.0


def reciprocal_rank(gold: list[str], retrieved_ids: list[str]) -> float:
    gold_set = set(gold)
    for i, rid in enumerate(retrieved_ids):
        if rid in gold_set:
            return 1.0 / (i + 1)
    return 0.0


# --- answer metrics (per query) -----------------------------------------

def groundedness(citations: list[str], retrieved_ids: list[str]) -> float:
    """Fraction of cited sections that were actually retrieved (no hallucinated
    citations). 0.0 if the answer cites nothing, since an uncited answer over a
    regulatory corpus is not grounded."""
    if not citations:
        return 0.0
    retrieved = set(retrieved_ids)
    return sum(1 for c in citations if c in retrieved) / len(citations)


def citation_hits_gold(citations: list[str], gold: list[str]) -> float:
    return 1.0 if any(c in set(gold) for c in citations) else 0.0


def keyword_recall(answer_text: str, must_include: list[str]) -> float:
    if not must_include:
        return 1.0
    low = answer_text.lower()
    return sum(1 for kw in must_include if kw.lower() in low) / len(must_include)


# --- bootstrap confidence intervals -------------------------------------

@dataclass(frozen=True)
class Stat:
    mean: float
    lo: float      # lower bound of the CI
    hi: float      # upper bound of the CI
    n: int

    def __str__(self) -> str:
        return f"{self.mean:.3f} [{self.lo:.3f}, {self.hi:.3f}] (n={self.n})"


def bootstrap_ci(
    scores: list[float],
    *,
    confidence: float = 0.95,
    iterations: int = 10_000,
    seed: int = 0,
) -> Stat:
    """Percentile bootstrap CI for the mean of per-item scores."""
    arr = np.asarray(scores, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return Stat(0.0, 0.0, 0.0, 0)
    if n == 1:
        return Stat(float(arr[0]), float(arr[0]), float(arr[0]), 1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(iterations, n))
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return Stat(float(arr.mean()), float(lo), float(hi), n)
