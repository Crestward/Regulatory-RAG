# regrag - a clone-and-run, bring-your-own-model RAG pipeline

A retrieval-augmented question-answering pipeline you **clone and run on your own
machine**, plugging in **your own model** - a local LLM (Ollama / LM Studio /
vLLM) *or* a cloud API (any OpenAI-compatible endpoint, or Anthropic) - and
**your own corpus**. It's built **evals-first**: retrieval quality and answer
quality are measured separately, every number carries a bootstrap confidence
interval, and the whole thing runs **offline with no API key** out of the box.

The shipped example corpus is **real, official, redistributable regulatory
text** - the Financial Services and Markets Act 2000 (FSMA 2000), ingested from
[legislation.gov.uk](https://www.legislation.gov.uk/ukpga/2000/8) under the Open
Government Licence - but you can point it at any folder of documents.

> **Status:** runs end-to-end locally - pipeline, BYO-model provider layer
> (local / OpenAI-compatible / Anthropic), real ingestion, custom eval harness,
> model-comparison + LLM-judge, and CLI. Packaging polish and optional hosting
> are the remaining milestones (see [Roadmap](#roadmap)).

```text
$ python -m regrag ask "Is the Financial Services Authority the current regulator under FSMA 2000?"

The body corporate previously known as the Financial Services Authority is
renamed as the Financial Conduct Authority. [FSMA 2000 s.1A]

Note: FSMA 2000 s.1 (as enacted) is superseded by FSMA 2000 s.1A and should not
be relied on for in-scope business.
------------------------------------------------------------
backend: extractive   citations: FSMA 2000 s.1A
```

That "superseded" note is the point: in regulation, answering from an out-of-date
rule is worse than not answering (see the [trap evals](#results)). The offline
extractive answerer runs with no key; plug in a model for fluent prose.

---

## Why this exists

Most RAG demos ship a chatbot and no evidence it works. This project inverts
that: the retrieval and answering code is deliberately small and auditable, and
the **eval suite is the headline artifact**. It scores three things independently,
because they fail for different reasons, over a regulatory corpus where
getting the *current* rule (not a superseded one) actually matters.

- **Retrieval, scored on its own:** `recall@k`, `hit@k`, `MRR` against gold
  section ids. A low number here is a retriever/chunking problem.
- **Answers, scored on their own:** groundedness (no hallucinated citations),
  gold-citation rate, and keyword recall. A low number *with* high retrieval is
  a generation problem.
- **Planted traps:** a genuinely superseded provision sits in the corpus - the
  Financial Services Authority named in FSMA 2000 s.1 *as enacted*, replaced by
  the Financial Conduct Authority in s.1A from 1 April 2013. A trustworthy
  assistant must reach the current provision and flag the superseded one - not
  quote it as if it were in force.

Every aggregate is reported as `mean [95% CI]` via a percentile bootstrap,
because eval sets this size produce noisy point estimates and a single number
would overclaim.

---

## Results (offline baseline, real corpus)

Reproduce with `python -m evals.run_evals`. These are the **offline extractive
answerer**, default retrieval (**hybrid**, `tfidf` dense component, zero deps),
`top_k=5`. Setting `ANTHROPIC_API_KEY` (or any BYO model) swaps in generated
answers, which lift the answer-quality metrics (the extractive baseline only
surfaces 1-2 paragraphs, so its `keyword_recall` is intentionally weak).

Corpus: 26 FSMA 2000 sections (25 in force + 1 superseded). Eval sets: 40 golden
Q&A (dev/test split, 5 topic areas), 6 traps, 8 abstention cases.

**Retrieval** (n=40) · **Answers** (n=40)

| retrieval | mean  | 95% CI         | answers          | mean  | 95% CI         |
|-----------|-------|----------------|------------------|-------|----------------|
| recall@k  | 0.875 | [0.750, 0.975] | groundedness     | 1.000 | [1.000, 1.000] |
| hit@k     | 0.875 | [0.750, 0.975] | cites_gold       | 0.850 | [0.725, 0.950] |
| MRR       | 0.806 | [0.688, 0.912] | keyword_recall   | 0.271 | [0.163, 0.388] |
|           |       |                | false_abstention | 0.000 | [0.000, 0.000] |

**Traps** (n=6): `trap_pass` 0.667 [0.333, 1.000] · **Abstention** (n=8):
`abstained` 0.000 - the extractive baseline has no retriever-agnostic confidence
signal, so it doesn't abstain; the LLM path abstains by instruction.

**Retrieval recall@5 by area** (test split recall 0.947):

| area | recall@5 | area | recall@5 |
|------|----------|------|----------|
| regulator | 1.000 | promotion | 0.800 |
| objectives | 1.000 | enforceability | 0.750 |
| prohibition | 0.769 | | |

**Retrieval ablation** (`python scripts/ablate_retrieval.py`; recall@5 / MRR, all 40):

| retriever | zero-dep (`tfidf`) | with dense model (`local`, MiniLM) |
|-----------|--------------------|------------------------------------|
| dense     | 0.850 / 0.738      | 0.900 / 0.729 |
| bm25      | 0.875 / 0.731      | 0.875 / 0.773 |
| **hybrid (default)** | **0.875 / 0.806** | **0.925 / 0.817** |

> Honest, discriminating numbers. **Hybrid (RRF of dense + BM25) wins**, and a real
> dense model (`REGRAG_EMBEDDER=local`) bridges the lexical gaps that sink pure
> TF-IDF - lifting recall to 0.925. Chunk tuning (500/100) added the MRR gain
> (0.738 → 0.806). `prohibition` remains the weakest area, and the extractive
> baseline still can't beat the precision traps - gaps Phase 6 targets (a real LLM
> + reranking + an LLM judge). An optional LLM reranker is wired in
> (`REGRAG_RERANK=1`).

---

## Easiest start - the web dashboard (no code, no `.env`)

```bash
git clone <this-repo> && cd regrag
pip install -e .
regrag serve            # → http://127.0.0.1:8000  (or: python -m regrag serve)
```

Open the page and drive the whole pipeline from a form: switch the **LLM**, the
**embedder**, the **retriever**, the **reranker**, **chunk size/overlap** and
**top-k**, point at **your own corpus**, and ask questions - each answer shows
its citations and the exact passages retrieved (superseded sections flagged). No
API key needed for the offline path. The dashboard is pure standard-library
(no FastAPI/uvicorn to install) and binds to localhost only. Every knob maps 1:1
to a `REGRAG_*` env var, so once you know what you want, the CLI/`.env` path
below scripts the same thing.

### …or with Docker (nothing but Docker installed)

```bash
docker compose up --build            # → http://localhost:8000   (Ctrl-C to stop)
```

That's the whole thing. Bring your own model/corpus with env vars at run time,
no rebuild (the vars pass through from your shell or a `.env` file):

```bash
# Anthropic:
ANTHROPIC_API_KEY=sk-ant-...  docker compose up --build
# A local Ollama running on the host:
REGRAG_LLM_BASE_URL=http://host.docker.internal:11434/v1 \
  REGRAG_LLM_MODEL=llama3.2   docker compose up --build
# Bring your own corpus - mount a folder and point the app at it:
CORPUS_DIR=./my-docs REGRAG_CORPUS_DIR=/corpus  docker compose up --build
```

Prefer plain `docker` (no compose)? The equivalents are `docker build -t regrag .`
then `docker run --rm -p 8000:8000 regrag` (add `-e ANTHROPIC_API_KEY=…` etc.), or
`make docker-build` / `make docker-run`.

The image installs only the core dependency (numpy), so the zero-key offline
path works immediately; the heavy local-LLM/embeddings extras (torch) are left
out on purpose - use a cloud or Ollama endpoint, or add them in a derived image.

## Clone → configure → run from the CLI (about 5 minutes)

```bash
git clone <this-repo> && cd regrag
pip install -e .

# 1. Run it now - no key, offline extractive answerer, shipped FSMA corpus:
regrag ask "What is the general prohibition under FSMA 2000?"

# 2. Bring your own model: copy an example config and edit it.
cp examples/local-ollama.env .env      # or examples/openai.env / examples/anthropic.env
regrag ask "..."                       # regrag auto-loads .env

# 3. Bring your own corpus: point at any folder of .md/.txt (PDF via `regrag ingest`).
REGRAG_CORPUS_DIR=./my-docs regrag ask "..."

regrag info                            # show resolved backends + corpus stats
```

`regrag` is the installed console script. If it isn't on your `PATH`, the
PATH-independent equivalent is **`python -m regrag …`** (works anywhere the
package is importable). `make help` lists one-command shortcuts.

## Quickstart (details)

```bash
pip install -e .            # or: pip install -r requirements.txt

# (optional) re-ingest the example corpus from legislation.gov.uk (cached)
python scripts/ingest_legislation.py

# Ask a question (offline extractive answerer, no key needed)
regrag ask "What is the general prohibition under FSMA 2000?"

# Interactive
regrag ask

# Real Claude-generated answers
export ANTHROPIC_API_KEY=sk-ant-...     # Windows: set ANTHROPIC_API_KEY=...
regrag ask "Are agreements made by an unauthorised person enforceable?"

# Run the eval suite (BYO: --gold / --traps to use your own sets)
python -m evals.run_evals
python -m evals.run_evals --ablate-k 1 3 5 8
python -m evals.run_evals --write        # persist JSON + markdown under evals/runs/
```

No API key? Everything still runs - the pipeline falls back to an extractive
answerer that stitches the top passages into a cited answer, which also serves
as the retrieval-only baseline in ablations. The corpus is committed, so you
don't need to run ingestion to try it.

---

## Bring your own model

The LLM is selected by config and auto-detected: set an OpenAI-compatible base
URL → that endpoint; else an Anthropic key → Anthropic; else the offline
extractive fallback. Force it with `REGRAG_LLM_PROVIDER`. Copy `.env.example`
to `.env`, or export the vars.

**A) Local model via Ollama (fully offline, no key):**

```bash
ollama serve && ollama pull llama3.1
export REGRAG_LLM_BASE_URL=http://localhost:11434/v1
export REGRAG_LLM_MODEL=llama3.1
python -m regrag.cli "What is the general prohibition under FSMA 2000?"
```

**B) Any OpenAI-compatible endpoint (OpenAI, vLLM, OpenRouter, LM Studio):**

```bash
export REGRAG_LLM_BASE_URL=https://api.openai.com/v1
export REGRAG_LLM_MODEL=gpt-4o-mini
export REGRAG_LLM_API_KEY=sk-...        # or OPENAI_API_KEY
```

**C) Anthropic (native SDK):**

```bash
export ANTHROPIC_API_KEY=sk-ant-...
export REGRAG_LLM_MODEL=claude-sonnet-5-5
```

**Embeddings are BYO too** (`REGRAG_EMBEDDER`): `tfidf` (default, no deps),
`local` (sentence-transformers), `openai` (any `/v1/embeddings` endpoint,
OpenAI or Ollama, via `REGRAG_EMBED_BASE_URL` / `REGRAG_EMBED_MODEL`), or
`voyage`. The CLI prints the resolved backend on startup.

| | local, keyless | cloud API |
|---|---|---|
| **LLM** | Ollama / LM Studio / vLLM (OpenAI-compatible) | OpenAI-compatible, Anthropic |
| **Embeddings** | `tfidf`, `local` (sentence-transformers), Ollama | OpenAI, Voyage |

Ready-to-copy configs live in `examples/` (`local-ollama.env`, `openai.env`,
`anthropic.env`).

---

## Bring your own corpus

The pipeline is domain-agnostic - FSMA 2000 is just the shipped example.

```bash
# A) Point at any folder of .md / .txt (loaded directly, recursively):
REGRAG_CORPUS_DIR=./my-docs regrag ask "..."

# B) Import a messy folder (incl. PDFs) into a clean corpus first:
pip install -e '.[pdf]'            # PDF support (pypdf)
regrag ingest ./my-docs --out data/mine
REGRAG_CORPUS_DIR=data/mine regrag ask "..."
```

Plain files get sensible metadata automatically (`section_id` from the path,
`title` from the first heading). For superseded-source handling and citations
you can add a `---` front-matter block (`section_id`, `status`, `superseded_by`,
`source_url`) - see `src/regrag/data/fsma2000/README.md`. Bring your own eval sets too:
`python -m evals.run_evals --gold my_qa.jsonl --traps my_traps.jsonl`.

---

## Compare your models (the BYO payoff)

Run several models through the same eval and get a side-by-side table - the
point of a BYO pipeline is seeing which model is actually good *on your data*.

```bash
# Objective metrics need no keys; --judge adds an LLM-graded correctness column.
python scripts/compare_models.py --models evals/models.example.json
python scripts/compare_models.py --judge          # set REGRAG_JUDGE_* for a fixed judge
```

Example run (3 answerers, n=15, this repo's corpus; local models via
`transformers`, CPU):

| model | cites_gold | keyword_recall | groundedness | latency_s |
|-------|-----------|----------------|--------------|-----------|
| extractive (no LLM) | **1.000** | 0.489 | **1.000** | 0.00 |
| SmolLM2-360M (local) | 0.000 | 0.600 | 0.000 | 4.55 |
| SmolLM2-135M (local) | 0.000 | **0.711** | 0.000 | 4.49 |

> **Why evals matter, in one table.** Ranked by `keyword_recall` alone, the
> *smallest* model "wins" (0.711) - but it scores **zero** on grounding and gold
> citation: it writes fluent prose and ignores the `[section_id]` citation
> instruction entirely. The extractive baseline cites perfectly but has thinner
> coverage. A capable model (a larger local model, or a cloud one via
> `ANTHROPIC_API_KEY` / an OpenAI-compatible endpoint) is expected to do both.
> Plug yours in and see.

**LLM judge + trust check.** `evals/judge.py` grades correctness with a model;
because judges are themselves fallible, `scripts/validate_judge.py` measures
agreement against a hand-labelled subset (`evals/judge_labels.jsonl`). With a
tiny judge (SmolLM2-360M) agreement was **0.50 (n=12)** - i.e. a coin flip, so
*don't trust a weak judge*; use a stronger one (`REGRAG_JUDGE_MODEL`).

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
| `regrag.sources.documents`   | Import any folder (md/txt/PDF) into the corpus format (`regrag ingest`). |
| `regrag.corpus`     | Load fenced markdown **or** plain .md/.txt folders (recursive) into `Document`s. |
| `regrag.ingest`     | Paragraph-aware chunking with overlap; keeps section back-pointers. |
| `regrag.embeddings` | Pluggable embedder: `tfidf` (default, pure-numpy), `local` (sentence-transformers), `voyage`. |
| `regrag.store`      | Hand-rolled cosine vector store with deterministic save/load. |
| `regrag.retrieve`   | Retrievers: dense (cosine), BM25, hybrid (RRF), rerank wrapper. |
| `regrag.rerank`     | Optional LLM-as-reranker over the BYO provider. |
| `regrag.llm`        | BYO LLM providers: OpenAI-compatible HTTP + native Anthropic SDK. |
| `regrag.generate`   | Shared grounded prompt over any provider; offline extractive fallback. |
| `regrag.pipeline`   | End-to-end wiring + corpus-agnostic citation extraction (`load_pipeline()`). |
| `evals/`            | The eval suite: datasets, metrics, harness, runner. |

**Model:** generation defaults to `claude-sonnet-5-5` (fast and capable); set
`ANTHROPIC_MODEL=claude-opus-5-5` for the most capable runs, or any model name for
your provider.

**Corpus override:** `REGRAG_CORPUS_DIR=/path/to/corpus` points the pipeline at
any directory of metadata-fenced markdown (e.g. the test fixture).

---

## The corpus

`src/regrag/data/fsma2000/` holds a scoped slice of **FSMA 2000** ingested from
legislation.gov.uk - the regulator-identity sections (FCA, PRA) and Part II
(Regulated and Prohibited Activities), plus the deliberately-superseded s.1
(as enacted) used by the trap evals. It is **Open Government Licence v3.0** and
committed with attribution (see `src/regrag/data/fsma2000/README.md`). It ships
*inside* the package (package data), so `pip install regrag` has a working
example corpus out of the box - no env var needed.

`tests/fixtures/fca_sample/` keeps the original small **synthetic** FCA Handbook
sample as a stable, offline test fixture. The pipeline is corpus-agnostic: any
directory of metadata-fenced markdown works.

---

## Design choices worth calling out

- **TF-IDF as the default retriever.** For regulatory text the right answer often
  shares exact terminology with the query. A transparent lexical baseline,
  hand-rolled in numpy, keeps the retrieval math auditable - the whole point when
  eval numbers get scrutinised. Dense backends are one env var away, and the
  ablation shows exactly where lexical retrieval runs out (Phase 3).
- **Retrieval scored separately from answers.** Mixing them hides *why* a score
  moved.
- **Bootstrap CIs on everything.** Small eval sets lie if you report bare means.
- **Superseded-source handling is a first-class, tested behaviour** - the
  regulatory-domain analogue of a hallucination guard, grounded in a real,
  dated supersession (FSA → FCA).

---

## Roadmap

Done: scaffold ✅, real corpus ingestion ✅, BYO-model provider layer ✅, BYO
corpus & clone-and-run UX ✅, expanded eval sets ✅, retrieval quality
(BM25/hybrid/rerank) ✅, model comparison & LLM-judge ✅. Next:

1. **Packaging & docs** - trivial clone-and-run adoption, demo, writeup.
2. *Optional:* local serving (API + UI), CI eval-gating, hosted demo +
   observability (the portfolio "live URL" signal).

Full phase breakdown in `tasks.md`; plain-language walkthroughs in `learning/`.

---

## Tests

```bash
pip install -e '.[dev]' && pytest -q      # 34 tests, offline, deterministic
```

Against the synthetic fixture and FSMA corpus: retrieval finds gold sections,
answers are grounded with no hallucinated citations, superseded sources are
flagged rather than asserted, BM25/RRF/rerank behave, the LLM judge parses and is
validated, embeddings are unit-norm, dataset keywords are checked against the
corpus, and bootstrap CIs bracket the mean.

---

## Project layout

```
src/regrag/        pipeline: corpus · ingest · embeddings · store · retrieve · rerank · llm · generate
  server.py        no-code web dashboard (stdlib http.server, zero extra deps)
  web/index.html   dashboard UI (self-contained, offline, no CDN)
  data/fsma2000/   example corpus - ships inside the package (FSMA 2000, OGL)
  sources/         corpus ingesters: legislation.gov.uk (FSMA) + generic folder/PDF import
evals/             harness · metrics · judge · golden/ traps/ abstention/ sets · models.example.json
scripts/           build_index · ingest_legislation · ablate_retrieval · compare_models · validate_judge
tests/             34 offline tests (fixtures/fca_sample is the test corpus)
learning/          plain-language + technical walkthrough, one note per phase
docs/DESIGN.md     why it's built this way (evals-first · BYO · the trap)
Dockerfile         containerised dashboard (core deps only; BYO model via env)
docker-compose.yml one-command run (`docker compose up`); BYO model/corpus via env
tasks.md           phased build plan
```

## License & docs

- **Code:** MIT (`LICENSE`). **Example corpus** (`src/regrag/data/fsma2000/`): Open
  Government Licence v3.0 - public sector information from legislation.gov.uk, with attribution.
- **Design rationale:** [`docs/DESIGN.md`](docs/DESIGN.md).
- **How it was built, phase by phase:** [`learning/`](learning/).
- **Contributing:** [`CONTRIBUTING.md`](CONTRIBUTING.md).
