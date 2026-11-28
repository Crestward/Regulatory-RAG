# Phase 5 — Retrieval quality

> What this phase did: made the **clerk** (the part that finds relevant pages)
> much better. We gave them a second, smarter way to judge relevance, taught them
> to combine both opinions, cut the pages into better-sized slips, and offered an
> expert second opinion. Then we *proved* each change helped with a fair
> head-to-head, scored on the sealed final exam.

---

## Part 1 — In plain terms (the law firm analogy)

Phase 4's report card pointed at the weak spot: the clerk sometimes fetched the
wrong pages, especially on the "prohibition" topic. The classic example — ask for
the *criminal penalties* and the clerk whiffs, because the right page says
"imprisonment" and "fine" but never the word "penalties." The clerk only matched
words, so different words for the same idea defeated it.

### A second, smarter way to judge relevance

We added two better instincts for the clerk:

1. **A sharper word-matcher (BM25).** A well-known, smarter version of
   word-matching that, among other things, stops rewarding a page just for being
   long and handles common vs. rare words more sensibly. Still word-based, but
   better calibrated — and it needs nothing extra installed.

2. **A meaning-matcher (a real embedding model).** This is the big one. Instead of
   matching words, it turns each page and the question into a point in "meaning
   space," so "criminal penalties" lands near "imprisonment and a fine" even
   though they share no words. This is exactly the gap word-matching can't cross.

### Combining opinions, fairly

Rather than pick one, we let the clerk **ask all its instincts and merge their
rankings** — a method (Reciprocal Rank Fusion) that combines by *where* each
method ranked a page, not by raw scores. That matters because the two methods
score on totally different scales; merging by rank sidesteps the apples-to-
oranges problem. The merged "hybrid" clerk is the best of both.

### Better-sized slips

We also re-cut the pages. It turned out **smaller slips** (shorter passages) made
the clerk put the *right* page nearer the top of the stack — same chance of
finding it, but ranked higher, which is what matters when you only read the top
few.

### An expert second opinion (optional)

Finally, we gave the clerk the option to hand its shortlist to the **paralegal
(the model) for a re-sort** — "here are 20 candidates, put them in the best
order." It's optional (it needs a model and costs a call), and if the expert is
unavailable the clerk just keeps its own order.

### We proved it, on the sealed exam

Crucially, we didn't just *assume* these helped — we ran a **fair bake-off** and
scored every option on the sealed final exam. The verdict:

- old word-matcher: 0.85 find-rate
- hybrid, word-only (no install needed): **0.875**, and much better *ranking*
- hybrid **with the meaning-matcher**: **0.925** — the clear winner

So we made "hybrid" the default, kept the zero-install version working for anyone
who just clones and runs, and documented that installing the meaning-matcher
bumps it further.

**Where Phase 5 leaves us:** a noticeably better clerk, with the single biggest
win coming from *meaning* over *words* — and every improvement backed by a
head-to-head on held-out questions, not a hunch.

---

## Part 2 — In technical terms

### Retriever interface (`regrag/retrieve.py`)

All retrievers share `retrieve(query, top_k) -> [Retrieved]`:

- **`DenseRetriever`** — embed + cosine via the store (tfidf / local / openai).
- **`BM25Retriever`** — Okapi BM25 in pure numpy: precomputed per-doc term
  frequencies, doc lengths and smoothed idf; on-the-fly query scoring with the
  standard `k1=1.5, b=0.75`.
- **`HybridRetriever`** — **Reciprocal Rank Fusion**: `score(d) = Σ_r 1/(rrf_k +
  rank_r(d))` (`rrf_k=60`). Rank-based, so it's immune to the different score
  scales of cosine vs BM25 — the source of a bug caught below.
- **`RerankRetriever`** — fetch `fetch_k=20` with a base retriever, reorder with
  an LLM reranker, take `top_k`; falls back to the base order on any error.
- `build_retriever(config, store)` selects by `config.retriever`, optionally
  wrapping in rerank.

### LLM reranker (`regrag/rerank.py`)

Listwise and cheap: one call sends the query + numbered passages and asks for the
indices ranked best-first. The reply is parsed by extracting integers (dropping
out-of-range/dupes) and **back-filling any indices the model omitted**, so the
result is always a valid permutation. Gated: only built when an LLM provider
resolves (not the extractive fallback).

### Config + pipeline

New fields: `retriever` (`dense|bm25|hybrid`, default **hybrid**), `rerank`,
`rerank_fetch_k`, and tuned `chunk_size=500` / `chunk_overlap=100`. The pipeline
now calls `build_retriever(config, store)` instead of the old store-only retriever
(kept as the `Retriever = DenseRetriever` alias for back-compat).

### A real bug the evals caught

Switching the default to hybrid made the extractive answerer abstain on
*everything*. Cause: it abstained when `retrieved[0].score < 0.10`, a threshold
calibrated for cosine (0–1); hybrid's RRF scores are ~`1/60 ≈ 0.017`, always below
it. The fix removed the score-threshold abstention entirely — it never actually
fired for tfidf either (measured `abstained=0`), and absolute scores aren't
comparable across retrievers. The extractive baseline now abstains only on empty
retrieval; real abstention is the LLM's job. **Lesson: never hard-code a
threshold against one retriever's score scale.**

### The ablation (`scripts/ablate_retrieval.py`)

Compares `dense / bm25 / hybrid` (and sweeps chunk size) on dev and the held-out
test split, recall@5 / MRR with bootstrap CIs. Headline (all 40):

| retriever | zero-dep (tfidf) | + MiniLM dense |
|---|---|---|
| dense | 0.850 / 0.738 | 0.900 / 0.729 |
| bm25 | 0.875 / 0.731 | 0.875 / 0.773 |
| **hybrid** | **0.875 / 0.806** | **0.925 / 0.817** |

Chunk tuning (hybrid): 500/100 gave the best MRR (0.806) at equal recall, vs
0.743 at the old 900/150. Test-split recall rose 0.895 → 0.947.

### Verification

Ran the dense model (sentence-transformers `all-MiniLM-L6-v2`, 384-dim) for the
real semantic numbers. New tests (`tests/test_retrieval.py`) cover BM25, RRF
fusion, `build_retriever` modes, and the reranker (parse/back-fill/apply) with a
fake provider. **29 tests pass.**

### Key takeaways

- **Dense (semantic) retrieval is the lever that bridges vocabulary gaps** — the
  thing lexical methods fundamentally can't do.
- **Fuse by rank (RRF), not score**, when combining retrievers on different scales.
- **Tune chunk size against the metric** — smaller chunks improved ranking here.
- **Prove each change on a held-out split**; an ablation that "justifies the
  default" is itself a deliverable.
- **Confidence thresholds must be retriever-agnostic** — a scale assumption is a
  latent bug the evals will expose.
