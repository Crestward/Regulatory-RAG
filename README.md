# regrag — a regulatory-RAG assistant over the FCA Handbook

A retrieval-augmented question-answering assistant for UK financial regulation,
built **evals-first**: retrieval quality and answer quality are measured
separately, every number carries a bootstrap confidence interval, and the whole
suite runs offline so results are reproducible without an API key.

> **Status:** local scaffold. The pipeline, the custom eval harness, and the CLI
> run end-to-end today. A live deployment, CI eval-gating, and an observability
> dashboard are the next milestones (see [Roadmap](#roadmap)).

---

## Why this exists

Most RAG demos ship a chatbot and no evidence it works. This project inverts
that: the retrieval and answering code is deliberately small and auditable, and
the **eval suite is the headline artifact**. It scores three things independently
— because they fail for different reasons — over a regulatory corpus where
getting the *current* rule (not a superseded one) actually matters.

- **Retrieval, scored on its own:** `recall@k`, `hit@k`, `MRR` against gold
  section ids. A low number here is a retriever/chunking problem.
- **Answers, scored on their own:** groundedness (no hallucinated citations),
  gold-citation rate, and keyword recall. A low number *with* high retrieval is
  a generation problem.
- **Planted traps:** deprecated/superseded Handbook sections sit in the corpus.
  A trustworthy assistant must reach the *current* rule and flag the superseded
  one — not quote it as if it were in force.

Every aggregate is reported as `mean [95% CI]` via a percentile bootstrap,
because eval sets this size produce noisy point estimates and a single number
would overclaim.

---

## Results (offline baseline)

Reproduce with `python -m evals.run_evals`. These are the **offline extractive
answerer** at `top_k=5`, `tfidf` retrieval — the zero-dependency baseline that
needs no API key. Setting `ANTHROPIC_API_KEY` swaps in Claude-generated answers,
which lift the answer-quality metrics (the extractive baseline only surfaces
1–2 paragraphs, so its `keyword_recall` is intentionally weak).

**Retrieval** (n=10)

| metric    | mean  | 95% CI           |
|-----------|-------|------------------|
| recall@k  | 1.000 | [1.000, 1.000]   |
| hit@k     | 1.000 | [1.000, 1.000]   |
| MRR       | 0.950 | [0.850, 1.000]   |

**Answers** (n=10)

| metric          | mean  | 95% CI           |
|-----------------|-------|------------------|
| groundedness    | 1.000 | [1.000, 1.000]   |
| cites_gold      | 1.000 | [1.000, 1.000]   |
| keyword_recall  | 0.317 | [0.100, 0.583]   |

**Traps** (n=3)

| metric              | mean  | 95% CI           |
|---------------------|-------|------------------|
| trap_pass           | 1.000 | [1.000, 1.000]   |
| flagged_superseded  | 1.000 | [1.000, 1.000]   |

**Retrieval ablation** over `top_k` (`python -m evals.run_evals --ablate-k 1 3 5 8`):

| top_k | recall@k           | MRR                |
|-------|--------------------|--------------------|
| 1     | 0.900 [0.700,1.000]| 0.900 [0.700,1.000]|
| 3     | 1.000 [1.000,1.000]| 0.950 [0.850,1.000]|
| 5     | 1.000 [1.000,1.000]| 0.950 [0.850,1.000]|
| 8     | 1.000 [1.000,1.000]| 0.950 [0.850,1.000]|

> The corpus is a small synthetic sample (7 sections), so retrieval saturates
> quickly — the point of the scaffold is that the *measurement* is real and
> rerunnable. The numbers get interesting once the real Handbook is ingested
> (see Roadmap).

---

## Quickstart

```bash
pip install -e .            # or: pip install -r requirements.txt

# Ask a question (offline extractive answerer, no key needed)
python -m regrag.cli "What are the FCA Principles for Businesses?"

# Interactive
python -m regrag.cli

# Real Claude-generated answers
export ANTHROPIC_API_KEY=sk-ant-...     # Windows: set ANTHROPIC_API_KEY=...
python -m regrag.cli "How must a firm handle client money?"

# Run the eval suite
python -m evals.run_evals
python -m evals.run_evals --ablate-k 1 3 5 8
python -m evals.run_evals --write        # persist JSON + markdown under evals/runs/
```

No API key? Everything still runs — the pipeline falls back to an extractive
answerer that stitches the top passages into a cited answer, which also serves
as the retrieval-only baseline in ablations.

---

## Architecture

```
question ─▶ retrieve ─▶ (chunks + scores) ─▶ generate ─▶ cited answer
             │                                   │
      VectorStore (cosine)              Claude  or  extractive fallback
             │                                   │
      TfidfEmbedder / dense            grounded, [section-id] citations,
      (pluggable)                      refuses to rely on superseded sources
```

| Module | Responsibility |
|--------|----------------|
| `regrag.corpus`     | Parse metadata-fenced Handbook markdown into `Document`s. |
| `regrag.ingest`     | Paragraph-aware chunking with overlap; keeps section back-pointers. |
| `regrag.embeddings` | Pluggable embedder: `tfidf` (default, pure-numpy), `local` (sentence-transformers), `voyage`. |
| `regrag.store`      | Hand-rolled cosine vector store with deterministic save/load. |
| `regrag.retrieve`   | Typed retrieval results (rerank/hybrid slot in here). |
| `regrag.generate`   | Grounded generation via Claude, with an offline extractive fallback. |
| `regrag.pipeline`   | End-to-end wiring + citation extraction (`load_pipeline()`). |
| `regrag.fetch`      | Stub for real Handbook ingestion (contract documented). |
| `evals/`            | The eval suite: datasets, metrics, harness, runner. |

**Model:** generation defaults to `claude-opus-5-5` (Anthropic's recommended
default); set `ANTHROPIC_MODEL=claude-sonnet-5-5` for cheaper/faster eval sweeps.

---

## The corpus

`data/fca_handbook/` holds a **small synthetic, paraphrased** sample of FCA
Handbook sections (so no copyrighted text is shipped), including deliberately
*superseded* sections used by the trap evals. The pipeline is corpus-agnostic:
point `regrag.fetch.fetch_handbook()` at the real Handbook and nothing else
changes. See `data/fca_handbook/README.md` for the file format.

---

## Design choices worth calling out

- **TF-IDF as the default retriever.** For regulatory text the right answer
  usually shares exact terminology with the query ("client money",
  "suitability"). A transparent lexical baseline, hand-rolled in numpy, keeps the
  retrieval math auditable — which is the entire point when the eval numbers get
  scrutinised. Dense backends are one env var away.
- **Retrieval scored separately from answers.** Mixing them hides *why* a score
  moved. They live in separate evaluators with separate datasets' fields.
- **Bootstrap CIs on everything.** Small eval sets lie if you report bare means.
- **Superseded-source handling is a first-class, tested behaviour**, not an
  afterthought — it's the regulatory-domain analogue of a hallucination guard.

---

## Roadmap

This scaffold closes the "working local RAG + real evals" step. Next, toward the
portfolio goal of *a live URL with a real eval suite*:

1. **Real ingestion** — implement `fetch_handbook()` against the live FCA
   Handbook; regenerate corpus + gold/trap sets.
2. **CI eval-gating** — run `evals/run_evals.py` in CI and fail the build on a
   regression below committed thresholds.
3. **Live deployment** — serve the pipeline behind an API + minimal UI at a
   custom-domain URL.
4. **Observability** — traces, cost, latency, and groundedness scores on a live
   dashboard.
5. **LLM-judge correctness** — add an optional Claude judge alongside the
   keyword metric for answer accuracy.

---

## Tests

```bash
pytest -q
```

Offline, deterministic: retrieval finds gold sections, answers are grounded with
no hallucinated citations, superseded sources are flagged rather than asserted,
embeddings are unit-norm, and bootstrap CIs bracket the mean.
