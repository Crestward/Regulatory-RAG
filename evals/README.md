# The eval suite

Retrieval, answers, traps, and abstention are scored **separately** — they fail
for different reasons — and every aggregate is reported as `mean [95% CI]` via a
percentile bootstrap, because these sets are small.

```bash
python -m evals.run_evals                     # full suite at the configured top_k
python -m evals.run_evals --ablate-k 1 3 5 8  # retrieval ablation
python -m evals.run_evals --write             # persist JSON + markdown under runs/
# BYO corpus: supply your own sets
python -m evals.run_evals --gold my_qa.jsonl --traps my_traps.jsonl --abstention my_oos.jsonl
```

## Datasets

| File | What it tests |
|------|---------------|
| `golden/qa.jsonl` | Answerable questions — retrieval + answer quality. |
| `traps/traps.jsonl` | Must reach the *right* / *current* section, not a superseded or near-duplicate one. |
| `abstention/abstention.jsonl` | Out-of-scope questions — the system should decline, not fabricate. |

### `golden/qa.jsonl`
One JSON object per line:

- `id`, `question`
- `gold_section_ids` — the section(s) that *should* be retrieved (ground truth).
- `must_include` — keywords a correct grounded answer should contain. **Every
  keyword must literally appear in the gold section's text** — enforced by
  `tests/test_evals.py`, so a typo fails CI rather than silently mis-scoring.
- `area` — topic bucket (`regulator`, `objectives`, `prohibition`, `promotion`,
  `enforceability`) → per-area recall breakdown.
- `split` — `dev` (tune against this) or `test` (**the honest headline; never
  tune against it**).

### `traps/traps.jsonl`
- `gold_section_ids` — the correct/current section.
- `forbidden_section_ids` — the tempting wrong one (a superseded source, or a
  near-duplicate). Citing it (without flagging it superseded) fails the trap.
- `require_superseded_flag` — if true, the answer must explicitly flag the
  superseded source.
- `kind` — `superseded` (FSA→FCA) or `confusion` (precision: s.26 vs s.27, …).

### `abstention/abstention.jsonl`
- `id`, `question`, `note`. Questions the corpus genuinely can't answer. Passing
  = the answer is detected as an abstention (`harness._is_abstention`, which
  matches *meta-statements* like "cannot find … in the provided extracts", not
  the word "not" in legal text).

## Metrics (in `metrics.py` / `harness.py`)

- **Retrieval:** `recall@k`, `hit@k`, `MRR` over `gold_section_ids`.
- **Answers:** `groundedness` (no hallucinated citations), `cites_gold`,
  `keyword_recall`, `false_abstention` (should be ~0 on answerable questions).
- **Traps:** `trap_pass`, `cites_gold`, `flagged_superseded`.
- **Abstention:** `abstained` (fraction of out-of-scope questions declined).

## Annotation method

Questions were written against the ingested FSMA 2000 sections, one primary gold
section each, phrased the way a user would ask (not quoting the section).
`must_include` keywords were taken verbatim from the gold section's own wording,
then machine-checked against the corpus. Splits are roughly 55/45 dev/test,
stratified across areas. Trap pairs use real relationships in the corpus (the
FSA→FCA supersession; genuine near-duplicate sections). Abstention questions are
plausible finance questions whose answers are outside the ingested slice.

## Bringing your own

Point the three `--gold` / `--traps` / `--abstention` flags (or the
`REGRAG_EVAL_*` env vars) at your own jsonl files. Traps and abstention are
optional; golden is required. Keep the same fields.
