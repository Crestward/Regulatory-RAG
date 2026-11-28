# Phase 4 — Expanding & hardening the eval sets

> What this phase did: turned a toy exam into a **real exam**. More shelves, far
> more exam questions (sorted by topic, split into practice vs. final), trick
> questions that punish sloppiness, and — new — questions with *no answer in the
> library* to see whether the firm admits "I don't know" instead of bluffing.

---

## Part 1 — In plain terms (the law firm analogy)

A grader only tells you something useful if the exam is hard enough. Phase 0's
exam was 10 easy questions over 7 shelves — everyone aced it, so it told us
nothing. Phase 4 makes the exam *discriminating*.

### More shelves, a bigger exam

First we stocked more law — the firm's library roughly doubled (to 26 sections,
covering the regulators, their statutory objectives, the ban on unlicensed
activity, financial promotions, and when contracts are unenforceable). Then we
wrote **40 exam questions** across those topics, phrased the way a real client
would ask ("What are the penalties for…?") rather than quoting the statute.

### Two piles: practice and final

We split the questions into a **practice set** and a sealed **final-exam set**.
You're allowed to study against the practice set and tweak the firm to do better
on it. You are *not* allowed to peek at the final. That separation is what keeps
future "improvements" honest: if we only ever tune against questions we can see,
we're just memorising the answer key. The final-exam score is the one we trust.

### Sorted by topic

Every question is tagged with its topic, so the grader can say not just "85%
overall" but "**100% on regulators, but only 69% on the prohibition topic**."
That's gold: it tells us *exactly* where the weak shelf is, so later work can aim
at it instead of guessing.

### Trick questions that punish sloppiness

We kept the "superseded" trap (the old FSA vs. the current FCA) and added
**look-alike traps**: two sections that sound almost identical — agreements made
*by* an unlicensed person vs. *through* one; the regulator's "consumer
protection" objective vs. the insurer's "policyholder protection" objective. A
careless paralegal grabs the first plausible page; a careful one picks the exact
right one. The exam now rewards precision, not just being in the right
neighbourhood.

### The "I don't know" test

The biggest addition: **questions the library simply can't answer** — tax rates,
Basel capital rules, the FCA's email address. A trustworthy firm should say
"that's not in our materials," not confidently make something up. So we added an
**abstention exam** and a metric for it.

Here's the honest, instructive result: our cheap stand-in paralegal **can't tell**
these apart from real questions. Why? It judges relevance purely by shared words,
and an off-topic finance question still shares words like "financial" and
"regulated" with the shelves — enough that it scores about the same as some real
questions. There's no clean line to draw. That's not a failure of the exam; it's
the exam **revealing a real weakness** of word-matching, one that a smarter
relevance method (or an actual model, which can just *say* "not covered") will
fix in later phases.

### One subtle fix

Our "did it say I-don't-know?" detector was initially too trigger-happy — it saw
the word "not" in ordinary legal text ("a person who is *not* authorised…") and
mistook it for the paralegal refusing to answer. We tightened it to only count
real refusals ("cannot find… in the provided extracts"), so the metric measures
what it claims to.

**Where Phase 4 leaves us:** a genuinely informative report card. Scores sit in
the honest middle (not a suspicious 100%), each with an error bar, broken down by
topic and by practice-vs-final, with trick questions and an "I don't know" test —
pointing a clear finger at what Phases 5–6 should improve.

---

## Part 2 — In technical terms

### Corpus expansion + a resilient ingester

Widened `scripts/ingest_legislation.py` to ~27 FSMA sections across five themes →
**26 ingested** (25 in force + the superseded s.1 trap; s.40 repealed-skipped).
A transient `504` had aborted the whole run, so `FsmaIngester.ingest` now
**catches per-section fetch errors and continues** (records an `error:` status),
and the script reports skipped/errored counts. Re-runs retry only the failures
(cache serves the rest).

### Eval sets (`evals/`)

- **`golden/qa.jsonl`** — 40 items, each with `gold_section_ids`, `must_include`
  keywords, an `area` (`regulator`/`objectives`/`prohibition`/`promotion`/
  `enforceability`), and a `split` (`dev`/`test`, ~55/45).
- **`traps/traps.jsonl`** — 6: the three FSA→FCA `superseded` traps plus three
  `confusion` traps using genuine near-duplicates (`forbidden_section_ids` is the
  tempting wrong section).
- **`abstention/abstention.jsonl`** — 8 out-of-scope questions.
- **`evals/README.md`** documents the schema and annotation method.

### Metrics & harness

- `evaluate_abstention` → `abstained` (fraction of OOS questions declined).
- `evaluate_answers` gained `false_abstention` (should be ~0 on answerable Qs)
  and now carries `area`/`split`; `evaluate_retrieval` carries them too.
- `_is_abstention` is a **tightened** regex: it matches meta-statements ("cannot
  find … in the provided extracts", "do not contain the answer") but not the word
  "not" in legal prose — the fix that took `false_abstention` from 0.15 → 0.00.
- `ExtractiveGenerator` abstains when the top cosine score `< ABSTAIN_SCORE`
  (0.10); for the LLM path, abstention is instructed in the system prompt.

### Runner (`evals/run_evals.py`)

Adds an Abstention block, a **per-split** recall table (dev vs. test — test is the
headline, never tuned against), and a **per-area** recall table. `--abstention`
flag + `REGRAG_EVAL_ABSTENTION` override; traps/abstention optional.

### Why the baseline can't abstain (measured, not assumed)

Diagnostic over the 8 OOS questions: top cosine `0.138–0.242`; the lowest real
questions: `0.111–0.171`. **They overlap**, so no single threshold separates them
without wrongly silencing real questions. Hence `abstained ≈ 0` for tfidf — an
honest, measured limitation that motivates dense retrieval / LLM judgment.

### Tests (`tests/test_evals.py`)

Dataset sanity is now enforced: every `must_include` keyword must literally appear
in its gold section's text (a typo fails CI), gold sections must exist, traps'
gold ≠ forbidden, splits/areas present, and the abstention detector's precision.
**23 tests pass.**

### Key takeaways

- **An eval is only as good as it is discriminating.** Saturated 100% scores teach
  nothing; aim for the honest middle with error bars.
- **Freeze a test split and never tune against it** — otherwise you measure
  memorisation, not generalisation.
- **Slice by category** to localise weakness (per-area recall found `prohibition`).
- **Measuring "I don't know" matters** — and the baseline failing it is a finding,
  not a bug.
- **Validate the dataset in CI** (keywords vs. source text) so eval typos can't
  silently corrupt the numbers.
