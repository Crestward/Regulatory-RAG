# regrag — a regulatory-RAG assistant over UK financial legislation

A retrieval-augmented question-answering assistant for UK financial regulation,
built **evals-first**: retrieval quality and answer quality are measured
separately, every number carries a bootstrap confidence interval, and the whole
suite runs offline so results are reproducible without an API key.

The corpus is **real, official, redistributable regulatory text** —
the Financial Services and Markets Act 2000 (FSMA 2000), ingested from
[legislation.gov.uk](https://www.legislation.gov.uk/ukpga/2000/8) under the Open
Government Licence.

> **Status:** local scaffold + real corpus. The pipeline, the custom eval
> harness, real ingestion, and the CLI run end-to-end today. A live deployment,
> CI eval-gating, and an observability dashboard are the next milestones (see
> [Roadmap](#roadmap)).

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
- **Planted traps:** a genuinely superseded provision sits in the corpus — the
  Financial Services Authority named in FSMA 2000 s.1 *as enacted*, replaced by
  the Financial Conduct Authority in s.1A from 1 April 2013. A trustworthy
  assistant must reach the current provision and flag the superseded one — not
  quote it as if it were in force.

Every aggregate is reported as `mean [95% CI]` via a percentile bootstrap,
because eval sets this size produce noisy point estimates and a single number
would overclaim.

---

## Results (offline baseline, real corpus)

Reproduce with `python -m evals.run_evals`. These are the **offline extractive
answerer** at `top_k=5`, `tfidf` retrieval — the zero-dependency baseline that
needs no API key. Setting `ANTHROPIC_API_KEY` swaps in Claude-generated answers,
which lift the answer-quality metrics (the extractive baseline only surfaces
1–2 paragraphs, so its `keyword_recall` is intentionally weak).

**Retrieval** (n=10)

| metric    | mean  | 95% CI           |
|-----------|-------|------------------|
| recall@k  | 0.900 | [0.700, 1.000]   |
| hit@k     | 0.900 | [0.700, 1.000]   |
| MRR       | 0.850 | [0.600, 1.000]   |

**Answers** (n=10)

| metric          | mean  | 95% CI           |
|-----------------|-------|------------------|
| groundedness    | 1.000 | [1.000, 1.000]   |
| cites_gold      | 0.900 | [0.700, 1.000]   |
| keyword_recall  | 0.400 | [0.167, 0.633]   |

**Traps** (n=3)

| metric              | mean  | 95% CI           |
|---------------------|-------|------------------|
| trap_pass           | 0.667 | [0.000, 1.000]   |
| flagged_superseded  | 0.667 | [0.000, 1.000]   |

**Retrieval ablation** over `top_k` (`python -m evals.run_evals --ablate-k 1 3 5 8`):

| top_k | recall@k            | MRR                 |
|-------|---------------------|---------------------|
| 1     | 0.800 [0.500,1.000] | 0.800 [0.500,1.000] |
| 3     | 0.900 [0.700,1.000] | 0.850 [0.600,1.000] |
| 5     | 0.900 [0.700,1.000] | 0.850 [0.600,1.000] |
| 8     | 1.000 [1.000,1.000] | 0.875 [0.700,1.000] |

> These numbers are **honestly imperfect**, which is the point. The lexical
> baseline misses one question ("criminal penalties for the general prohibition"
> shares no words with the offence section's "imprisonment/fine/liable"), and the
> crude extractive answerer fails one adversarial trap — exactly the retrieval and
> generation gaps that Phases 3–4 target. The ablation shows the missed gold
> section only becomes reachable at `top_k=8`.

---

## Quickstart

```bash
pip install -e .            # or: pip install -r requirements.txt

# (optional) re-ingest the corpus from legislation.gov.uk (responses are cached)
python scripts/ingest_legislation.py

# Ask a question (offline extractive answerer, no key needed)
python -m regrag.cli "What is the general prohibition under FSMA 2000?"

# Interactive
python -m regrag.cli

# Real Claude-generated answers
export ANTHROPIC_API_KEY=sk-ant-...     # Windows: set ANTHROPIC_API_KEY=...
python -m regrag.cli "Are agreements made by an unauthorised person enforceable?"

# Run the eval suite
python -m evals.run_evals
python -m evals.run_evals --ablate-k 1 3 5 8
python -m evals.run_evals --write        # persist JSON + markdown under evals/runs/
```

No API key? Everything still runs — the pipeline falls back to an extractive
answerer that stitches the top passages into a cited answer, which also serves
as the retrieval-only baseline in ablations. The corpus is committed, so you
don't need to run ingestion to try it.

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
| `regrag.sources.legislation` | Ingest FSMA 2000 from legislation.gov.uk (polite, cached, CLML parsing). |
| `regrag.corpus`     | Parse metadata-fenced markdown into `Document`s. |
| `regrag.ingest`     | Paragraph-aware chunking with overlap; keeps section back-pointers. |
| `regrag.embeddings` | Pluggable embedder: `tfidf` (default, pure-numpy), `local` (sentence-transformers), `voyage`. |
| `regrag.store`      | Hand-rolled cosine vector store with deterministic save/load. |
| `regrag.retrieve`   | Typed retrieval results (rerank/hybrid slot in here). |
| `regrag.generate`   | Grounded generation via Claude, with an offline extractive fallback. |
| `regrag.pipeline`   | End-to-end wiring + corpus-agnostic citation extraction (`load_pipeline()`). |
| `evals/`            | The eval suite: datasets, metrics, harness, runner. |

**Model:** generation defaults to `claude-opus-5-5` (Anthropic's recommended
default); set `ANTHROPIC_MODEL=claude-sonnet-5-5` for cheaper/faster eval sweeps.

**Corpus override:** `REGRAG_CORPUS_DIR=/path/to/corpus` points the pipeline at
any directory of metadata-fenced markdown (e.g. the test fixture).

---

## The corpus

`data/fsma2000/` holds a scoped slice of **FSMA 2000** ingested from
legislation.gov.uk — the regulator-identity sections (FCA, PRA) and Part II
(Regulated and Prohibited Activities), plus the deliberately-superseded s.1
(as enacted) used by the trap evals. It is **Open Government Licence v3.0** and
committed with attribution (see `data/fsma2000/README.md`).

`tests/fixtures/fca_sample/` keeps the original small **synthetic** FCA Handbook
sample as a stable, offline test fixture. The pipeline is corpus-agnostic: any
directory of metadata-fenced markdown works.

---

## Design choices worth calling out

- **TF-IDF as the default retriever.** For regulatory text the right answer often
  shares exact terminology with the query. A transparent lexical baseline,
  hand-rolled in numpy, keeps the retrieval math auditable — the whole point when
  eval numbers get scrutinised. Dense backends are one env var away, and the
  ablation shows exactly where lexical retrieval runs out (Phase 3).
- **Retrieval scored separately from answers.** Mixing them hides *why* a score
  moved.
- **Bootstrap CIs on everything.** Small eval sets lie if you report bare means.
- **Superseded-source handling is a first-class, tested behaviour** — the
  regulatory-domain analogue of a hallucination guard, grounded in a real,
  dated supersession (FSA → FCA).

---

## Roadmap

Phases 0–1 are done (scaffold + real corpus). Next, toward *a live URL with a
real eval suite*:

1. ~~Real ingestion~~ ✅ (legislation.gov.uk, FSMA 2000).
2. **Expand & harden eval sets** — grow gold/trap sets until scores are
   non-saturated and informative.
3. **Retrieval quality** — dense/hybrid/rerank; beat the tfidf baseline on the
   held-out slice (the ablation already shows the gap).
4. **Answer quality & LLM-judge** — correctness beyond keyword overlap.
5. **Serving** — API + minimal UI, containerised.
6. **CI eval-gating** — fail the build on a regression below committed thresholds.
7. **Live deployment** — custom-domain URL.
8. **Observability** — traces, cost, latency, groundedness on a live dashboard.

Full phase breakdown in `tasks.md`; plain-language walkthroughs in `learning/`.

---

## Tests

```bash
pytest -q
```

Offline, deterministic, against the synthetic fixture: retrieval finds gold
sections, answers are grounded with no hallucinated citations, superseded
sources are flagged rather than asserted, embeddings are unit-norm, and
bootstrap CIs bracket the mean.
