# Phase 6 — Model comparison & the LLM judge

> What this phase did: built the thing the whole "bring your own model" idea was
> for — a **fair bake-off** that runs several models on the same questions and
> prints a scorecard. Then it added an automatic grader (a model grading other
> models' answers) and, crucially, **checked whether that grader can be trusted.**
> The results are a vivid lesson in why you measure instead of eyeballing.

---

## Part 1 — In plain terms (the law firm analogy)

The firm can hire any paralegal — someone local, a cloud expert, or the free
stand-in. Obvious question: **which one should you actually hire?** You can't tell
by vibes. So we built a bake-off: give every candidate the *same* exam, grade them
the *same* way, and put the scores next to each other.

### The scorecard

We ran three candidates through 15 exam questions and scored four things: did they
**cite the right page**, did they **mention the key facts**, were their citations
**real** (not made up), and **how slow** were they. We even wired up small real
models that run entirely on your own computer, so the bake-off works with no
accounts and no bills.

### The punchline (why evals beat eyeballing)

Here's the result, and it's the best argument for this whole project:

| candidate | right page? | key facts? | real citations? | speed |
|---|---|---|---|---|
| free stand-in (extractive) | **perfect** | medium | **perfect** | instant |
| small model (360M) | none | good | none | slow |
| tiny model (135M) | none | **best** | none | slow |

If you only looked at "did they mention the key facts," the **tiniest** model
looks like the winner. But look one column over: it **never cites a real page** —
it writes confident, fluent paragraphs and completely ignores the instruction to
point to its source. In a regulated setting that's the *worst* kind of answer:
plausible and unsourced. A single-number glance would have hired exactly the wrong
candidate. The scorecard catches it.

The honest takeaway for a user: the free stand-in is reliably sourced but shallow;
tiny local models are fluent but make things up; you'll want a genuinely capable
model (a bigger local one, or a cloud one) to get *both* — and now you can plug
yours in and see its row appear.

### An automatic grader — that we don't blindly trust

Judging "is this answer correct?" by keyword-matching is crude. So we added an
**LLM judge**: a model that reads the question, the correct source, and an answer,
and rules "correct" or "incorrect." Handy — but a grader can be wrong too. So we
did the responsible thing almost nobody does: we **graded the grader.** We
hand-labelled a dozen answers ourselves and checked how often the judge agreed.

With a tiny judge, agreement was **50%** — a coin flip. That's a finding, not a
failure: it tells you in numbers that a small judge is worthless and you need a
stronger one before you believe its verdicts. Measuring the judge is what keeps
you from replacing one unchecked opinion with another.

**Where Phase 6 leaves us:** the BYO promise is now real and *useful* — clone it,
point several models at your data, and get an honest, multi-metric scorecard,
plus an optional grader you know whether to trust.

---

## Part 2 — In technical terms

### Local models without a server (`TransformersProvider`)

A third provider in `regrag.llm`, alongside OpenAI-compatible and Anthropic: it
runs a Hugging Face instruct model via `transformers` on CPU — no server, no key.
Lazy-imported, model instances cached per process. Lets a fully offline machine
bring a real LLM (e.g. `HuggingFaceTB/SmolLM2-360M-Instruct`). `REGRAG_MAX_TOKENS`
was added so CPU generation can be capped.

### The sweep (`scripts/compare_models.py`)

Reads a JSON models list (each entry = config overrides: provider, model,
base_url, embedder, retriever), and for each builds a pipeline, runs
`evaluate_answers` over the golden set, and aggregates `cites_gold`,
`keyword_recall`, `groundedness`, and **latency** (now timed per answer in the
harness) with bootstrap CIs. `--judge` adds a graded-correctness column; `--limit`
bounds the run for speed. Output is a Markdown table.

### The judge (`evals/judge.py`)

`LLMJudge.score(question, answer, reference)` prompts a provider for a one-word
`CORRECT`/`INCORRECT` verdict (defaulting to INCORRECT on anything unclear, and
surviving provider errors). `build_judge` resolves a **separate** judge provider
from `REGRAG_JUDGE_*` (so the judge can be stronger than, and independent of, the
answerer), falling back to the main provider. `judge_answers` grades a model's
answers against each question's gold-section text.

### Validating the judge (`scripts/validate_judge.py` + `judge_vs_human`)

`evals/judge_labels.jsonl` holds hand-labels for a 12-item subset of the
*deterministic extractive baseline* (6 correct where retrieval hit gold, 6
incorrect where it missed — a balanced set). The script judges those same answers
and reports agreement. Measured: **0.50 (n=12)** with a 360M judge — chance level,
the quantitative "don't trust a weak judge" signal.

### What the numbers teach

- The small models' `cites_gold`/`groundedness` are **0.0** not because retrieval
  failed, but because they don't emit `[section_id]` citations — so
  `_extract_citations` finds nothing. Honest model-behaviour finding, surfaced by
  keeping grounding separate from content coverage.
- `keyword_recall` *rewards* the ramble, which is why it must never be read alone.
- Latency (~4.5 s/answer on CPU for a 360M model) is a real deployment signal the
  table makes visible.

### Tests

`tests/test_judge.py` covers verdict parsing, the garbage/`error` → INCORRECT
defaults, `judge_answers` mapping, and `judge_vs_human` agreement — all with a
fake provider (offline). **34 tests pass.**

### Key takeaways

- **A model is only "good" relative to a measured bar on your data** — the sweep
  makes "which model?" an experiment, not an opinion.
- **Never rank on one metric.** Grounding and citation are separate axes from
  content overlap, and the cheap metric can invert the ranking.
- **An LLM judge needs its own eval.** Grading the grader (judge-vs-human
  agreement) is what makes an automated correctness score trustworthy.
- **Local models are first-class** here — the BYO promise holds with zero keys.
