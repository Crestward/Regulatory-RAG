# Phase 0 — Scaffold & working local RAG

> **Note (after Phase 1):** Phase 0's synthetic corpus described below lived at
> `data/fca_handbook/`. Phase 1 made the real FSMA 2000 corpus the default and
> moved this synthetic sample to `tests/fixtures/fca_sample/`, where it now
> serves as the offline test fixture. Paths below refer to that original
> location; the concepts are unchanged.

> What this phase did: built the whole research desk end-to-end — the library,
> the clerk who fetches pages, the paralegal who writes cited answers, and the
> senior partner who grades them — small enough to inspect, and able to run on
> your laptop with no internet or API key.

---

## Part 1 — In plain terms (the law firm analogy)

Imagine you've opened a tiny law firm that answers questions about UK financial
regulation. You need four things, and in Phase 0 we built all four.

### 1. A library

You can't answer regulation questions without the regulations. So we stocked a
**small library**: a handful of "sections" from the FCA rulebook, each on its
own card with a label on top saying what it is — its reference number, its
title, and crucially **whether it's still in force or has been replaced**.

We used a *stand-in* library for now (short, rewritten summaries, not the real
copyrighted text) so we could build and test everything without waiting on the
real rulebook. One card is deliberately **stamped "SUPERSEDED"** — it's an old
rule that's been replaced. That card is a trap we set on purpose (more below).

### 2. A clerk who fetches the right pages

When a question comes in — "How must a firm handle client money?" — you don't
hand the whole library to the paralegal. You send a **clerk** to the shelves to
grab the *few* cards most likely to contain the answer.

How does the clerk know which cards are relevant? We gave them a simple,
reliable instinct: **look for shared important words**. If the question says
"client money" and a card repeats "client money" a lot, that card is probably
the one. The clerk ranks every card by how much its important words overlap with
the question, and brings back the top few. Common filler words ("the", "a",
"of") are ignored so they don't fool the clerk.

We also **cut the cards into smaller slips** before shelving them, so the clerk
can grab the exact relevant paragraph instead of a whole long section. Each slip
remembers which card it came from, so we can always cite the source.

### 3. A paralegal who writes a cited answer

The clerk's pages go to the **paralegal**, who writes the actual answer. Two
ironclad rules:

- **Only use the pages you were handed.** No answering from memory or guesswork.
- **Cite the page for everything** — in square brackets, like `[CASS 7.11]`.
- **Never present a SUPERSEDED rule as current.** If an old card shows up, say
  it's been replaced and point to the newer one.

We hired the paralegal in two forms. The **expensive expert** (an AI model,
Claude) writes fluent, well-reasoned answers — but only shows up when you give
the firm a key (an API key). When there's no key, a **plain-but-honest stand-in**
takes over: it simply stitches together the top pages and their citations. The
answers are rougher, but the firm **never stops working**, and we can test
everything for free.

### 4. A senior partner who grades the work

This is the part most firms skip, and it's the whole point of ours. The **senior
partner grades the clerk and the paralegal *separately*** — because when an
answer is bad, you need to know *whose fault it was*:

- **Grading the clerk (retrieval):** Did the right card make it into the stack?
  How high up? If the clerk keeps missing the right card, that's a fetching
  problem — no amount of good writing fixes it.
- **Grading the paralegal (answers):** Did every citation point to a page the
  clerk actually fetched (no invented references)? Did the answer mention the
  key facts?
- **The trap questions:** The partner keeps a stack of **trick questions**
  designed to tempt someone into quoting that SUPERSEDED card as if it were
  current law. A good paralegal spots the trap and flags the old rule instead of
  relying on it. We test this every single run.

One more thing the partner does: instead of saying "you scored 80%", they say
**"80%, give or take"** with an honest range. With only a handful of test
questions, a single number would be overconfident — the range tells the truth
about how sure we can be.

**Where Phase 0 leaves us:** a complete, miniature, working firm. The library is
a stand-in and the grades are near-perfect only because the library is tiny and
tidy — but every moving part is real and every grade is a real, repeatable
measurement. The later phases swap the stand-in library for the real rulebook
and make the questions hard enough that the grades start to mean something.

---

## Part 2 — In technical terms

Phase 0 is a complete **retrieval-augmented generation (RAG)** pipeline plus a
custom evaluation harness, all runnable offline. Mapping the analogy to the code
(`src/regrag/` and `evals/`):

### The library → corpus + chunking

- **`corpus.py`** parses the Handbook sample. Each section is a markdown file
  with a `---`-fenced metadata header (`section_id`, `title`, `status`,
  `superseded_by`, `effective_date`, `source_url`) and a body. It loads into a
  frozen `Document` dataclass. The corpus is **synthetic/paraphrased** on purpose
  — it exercises the pipeline without shipping copyrighted text.
- **`ingest.py`** does **paragraph-aware chunking**: it packs whole paragraphs up
  to `chunk_size` (~900 chars), then starts a new `Chunk`, carrying
  `chunk_overlap` (~150 chars) of tail context so a fact straddling a boundary is
  retrievable from both sides. Every `Chunk` keeps a back-pointer to its
  `section_id` — that's what makes citation and scoring possible.
- The **"superseded" card** is `cobs-9-2.md` (`status: superseded`,
  `superseded_by: COBS 9A.2`). It's the ground truth for the trap evals.

### The clerk → embeddings + vector store + retrieval

- **`embeddings.py`** turns text into vectors. The default is a hand-rolled
  **TF-IDF** embedder (pure numpy): **TF** (term frequency, sublinear/log-damped)
  rewards words that appear often in a chunk; **IDF** (inverse document frequency,
  smoothed) down-weights words common across *all* chunks (the "filler words"
  from the analogy). Rows are **L2-normalised**, so a dot product between two
  vectors equals their **cosine similarity**. It's pluggable: `local`
  (sentence-transformers, dense) and `voyage` (Voyage AI) are drop-in
  alternatives, imported lazily so they stay optional.
- **`store.py`** is a brute-force cosine **vector store**: it holds the chunk
  matrix and does `matrix @ query_vector` to score every chunk in one multiply,
  then `argpartition` for the top-k. At this corpus size, exact search is both
  fastest and fully auditable (no approximate-index behaviour to explain when the
  eval numbers get scrutinised). Save/load is **deterministic**: on load it
  re-fits the embedder on the stored chunk texts, reproducing the exact
  query-time vectoriser. FAISS/pgvector would slot in behind the same interface.
- **`retrieve.py`** wraps the store and returns typed `Retrieved(chunk, score,
  rank)` objects — the seam where reranking or hybrid retrieval goes later.

### The paralegal → generation

- **`generate.py`** has two backends behind one `generate()` call:
  - `ClaudeGenerator` — grounded generation via the Anthropic SDK
    (`claude-opus-5-5` by default), with a system prompt enforcing: answer only
    from the numbered sources, cite `[section_id]` inline, and **refuse to treat a
    `superseded` source as current** (point to `superseded_by` instead).
  - `ExtractiveGenerator` — the no-LLM fallback: stitches the top passages into a
    cited answer, dedupes by section, and only appends a superseded-warning when
    the superseded chunk actually ranks near the top. It doubles as the
    retrieval-only baseline in ablations.
  - `build_generator()` picks Claude iff `ANTHROPIC_API_KEY` is set, else the
    extractive fallback — which is why the demo and evals run offline.
- **`pipeline.py`** wires it together (`load_pipeline()` → `RagPipeline.answer()`)
  and extracts citations from the answer text with a regex, normalising them
  (e.g. `PRIN2.1` → `PRIN 2.1`).

### The senior partner → the eval harness

The core design decision: **retrieval and answer quality are scored separately**,
because they have different failure modes (bad recall = retriever/chunking;
bad groundedness *with* good recall = generation).

- **`evals/golden/qa.jsonl`** — gold Q&A: each has `gold_section_ids` (what
  *should* be retrieved) and `must_include` keywords (what a correct answer
  should contain).
- **`evals/traps/traps.jsonl`** — planted traps: `forbidden_section_ids` (the
  superseded ones) and `require_superseded_flag`.
- **`evals/metrics.py`** — the primitives:
  - *Retrieval:* `recall@k` (fraction of gold sections in the top-k), `hit@k`
    (any gold section present), `reciprocal_rank`/MRR (how high the first gold
    section ranked).
  - *Answers:* `groundedness` (fraction of citations that were actually
    retrieved — catches hallucinated references), `citation_hits_gold`,
    `keyword_recall`.
  - `bootstrap_ci` — a **percentile bootstrap**: resample the per-item scores
    10,000× with replacement, take the 2.5th/97.5th percentiles of the resampled
    means → a 95% confidence interval. This is the "80%, give or take" honesty,
    and it matters because n is small.
- **`evals/harness.py`** — `evaluate_retrieval` / `evaluate_answers` /
  `evaluate_traps` produce per-item score dicts. The trap check passes only if
  the answer reaches the current rule and doesn't present a superseded one as
  authority unless it explicitly flags it.
- **`evals/run_evals.py`** — aggregates with CIs, prints the three blocks, runs a
  `--ablate-k` sweep, and `--write`s a JSON + markdown run.

### What the Phase 0 numbers mean (and don't)

Retrieval and traps score ~1.0 because the corpus is tiny and clean — that's a
property of the *stand-in library*, not proof the system is finished.
`keyword_recall` is deliberately low (~0.32) for the extractive fallback: it only
surfaces 1–2 paragraphs, so it misses keywords a full Claude answer would
include. That the metric *drops* there is the point — it discriminates. The
scores become meaningful in Phase 1+ when the real Handbook is ingested and the
eval sets grow adversarial.

### Key takeaways

- **RAG = retrieve then generate**, with citations tying the answer to sources.
- **Chunking + embeddings + cosine search** is the whole of basic retrieval; TF-IDF
  is a strong, transparent baseline for terminology-heavy regulatory text.
- **Separating retrieval and answer metrics** is what makes failures diagnosable.
- **Confidence intervals** keep small-sample scores honest.
- **An offline fallback** makes the system testable for free and gives you a
  baseline to beat.
