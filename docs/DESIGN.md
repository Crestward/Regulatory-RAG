# Design notes

Why regrag is built the way it is. Three ideas do most of the work: **evals as
the primary artifact**, **bring-your-own-everything**, and a **domain-specific
trust test** (the superseded-source trap).

## 1. Evals-first, not chatbot-first

Most RAG demos ship a chatbot and no evidence it works. regrag inverts that: the
retrieval and generation code is deliberately small and auditable, and the **eval
suite is the headline**. Two principles make the numbers trustworthy:

- **Score retrieval and answers separately.** They fail for different reasons — a
  low `recall@k` is a retriever/chunking problem; low `groundedness` *with* good
  recall is a generation problem. Mixing them hides *why* a score moved, so
  `evals/harness.py` keeps `evaluate_retrieval`, `evaluate_answers`,
  `evaluate_traps`, and `evaluate_abstention` as separate passes.
- **Report `mean [95% CI]`, never bare means.** The eval sets are small (40
  golden Q&A), so a point estimate like "0.85 recall" overclaims. A percentile
  bootstrap (`metrics.bootstrap_ci`) gives an honest interval.

Two practices keep the evals from lying to us:

- **A frozen test split.** Questions are tagged `dev` / `test`; we tune against
  `dev` and report `test`. Tuning against the numbers you report is measuring
  memorisation, not generalisation.
- **Dataset validation in CI.** `tests/test_evals.py` checks every `must_include`
  keyword actually appears in its gold section, so an eval typo fails the build
  instead of silently corrupting a score.

The payoff showed up in Phase 6: ranked on `keyword_recall` alone, a 135M model
"won" — but it scored **0.0** on grounding and citation. One metric inverts the
ranking; the separated eval catches it. That is the entire argument for evals.

## 2. Bring your own everything (local-first, no lock-in)

The repo is the product: clone it, point it at your model and your documents, run
it on your machine. Nothing is hard-wired.

- **LLM** — one `complete(system, user)` interface (`regrag/llm.py`) with adapters
  for an OpenAI-compatible endpoint (covers Ollama / LM Studio / vLLM / OpenAI /
  OpenRouter in one HTTP adapter), the native Anthropic SDK, and local Hugging
  Face models via `transformers`. An offline **extractive** fallback means it runs
  with no key at all.
- **Embeddings** — `tfidf` (pure numpy, zero-dep default), local
  sentence-transformers, OpenAI-compatible, or Voyage.
- **Retrieval** — dense cosine, BM25, or their **hybrid** (Reciprocal Rank
  Fusion), with an optional LLM reranker.
- **Corpus** — any folder of `.md`/`.txt` (or PDF via `regrag ingest`); FSMA 2000
  is just the shipped example.

Design rule: **every feature has a keyless, offline path.** Provider selection is
auto-detected from config and **fails soft** — a bad endpoint degrades to the
extractive answerer with a clear message rather than crashing.

A subtle lesson this enforced: don't bake one backend's assumptions into shared
code. The extractive answerer once abstained on a cosine-score threshold; when the
default retriever became hybrid (whose RRF scores live on a different scale) it
abstained on *everything*. The fix was to make confidence retriever-agnostic.

## 3. The superseded-source trap (domain-specific trust)

In regulation, answering from an *out-of-date* rule is worse than not answering.
So "don't rely on a superseded source" is a **first-class, tested behaviour**, not
a nicety — the regulatory analogue of a hallucination guard.

It's grounded in a real, dated supersession: FSMA 2000 **s.1 as enacted** named
the *Financial Services Authority*; the FSA was replaced by the *Financial Conduct
Authority* in **s.1A** from 1 April 2013. The ingester pulls **both** versions and
marks the old one `superseded`. The trap evals then check that an answer reaches
the current rule and flags the old one rather than quoting it as live. Precision
("confusion") traps extend the idea to near-duplicate sections (agreements *by*
vs *through* an unauthorised person; FCA consumer-protection vs PRA insurance
objective).

## Why these choices read as senior

- **Honest, discriminating numbers** (recall 0.875, trap_pass 0.667, a weak judge
  at 0.50 agreement) instead of a suspicious 100%.
- **Measured limitations, not hidden ones** — e.g. "tfidf can't separate
  off-topic from on-topic (scores overlap), so the lexical baseline can't abstain."
- **The judge is itself evaluated** (judge-vs-human agreement) before any
  correctness number is trusted.
- **Everything reproduces** from committed scripts: `evals/run_evals.py`,
  `scripts/ablate_retrieval.py`, `scripts/compare_models.py`,
  `scripts/validate_judge.py`.

See `../learning/` for a plain-language + technical walkthrough of each build
phase, and `../tasks.md` for the roadmap.
