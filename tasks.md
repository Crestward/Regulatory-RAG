# regrag — Development Tasks

Phased build plan for **regrag — a clone-and-run, bring-your-own-model RAG
pipeline**. Each phase builds on the previous one and ends with a concrete
**exit criterion** — don't start the next phase until the current one's exit
criterion is met.

## Product definition

The **repo is the product**. Someone clones it, brings their own model (a local
LLM *or* a cloud API), points it at a corpus, and runs it on their own machine.

- **BYO model** — one provider interface; adapters for a local runtime
  (Ollama/LM Studio/vLLM), any OpenAI-compatible HTTP endpoint, and the native
  Anthropic SDK; offline extractive fallback as the zero-model baseline.
- **BYO corpus** — domain-agnostic; FSMA 2000 ships as the worked example.
- **Evals as proof + payoff** — the suite proves the pipeline works *and* lets a
  user compare their model/embeddings on their own data (retrieval vs. answer
  quality, separately, with confidence intervals).
- **Local-first, cloud-optional** — a fully-local path (local LLM + local
  embeddings, zero API keys) runs end-to-end. Hosting is optional.

Legend: `[x]` done · `[ ]` todo · `[~]` in progress

---

## Phase 0 — Scaffold & working local RAG ✅ (complete, 2026-11-27)

End-to-end local pipeline (corpus → chunk → tfidf store → retrieve → generate),
offline extractive fallback, eval suite scoring retrieval/answers/traps
separately with bootstrap CIs, CLI, tests. **Exit:** ✅ evals + tests pass offline.

---

## Phase 1 — Version control & real corpus ingestion ✅ (complete, 2026-11-27)

Git repo; real corpus pivoted to **FSMA 2000 via legislation.gov.uk** (official
CLML, Open Government Licence) after the FCA Handbook proved to be a blocked JS
app + copyright-encumbered. Polite cached ingester, repeal detection, real
FSA→FCA supersession trap. Synthetic sample kept as a test fixture.
**Exit:** ✅ index built from real text; evals run on it and surface genuine gaps.

- [ ] _Still pending: push to a public GitHub repo (needs the user's GitHub account)._

---

## Phase 2 — BYO provider layer (LLM + embeddings) ✅ (complete, 2026-11-27)

**Goal:** make both the **LLM** and the **embeddings** genuinely bring-your-own —
local or cloud — selected by config, with no hard dependency on any one provider.

### LLM
- [x] Provider interface (`regrag.llm`): `complete(system, user, …) -> text`
- [x] Adapter: **OpenAI-compatible HTTP** (OpenAI, Ollama, LM Studio, vLLM,
  OpenRouter, Together) via raw HTTP — base URL + model + key from config, no extra dep
- [x] Adapter: **Anthropic SDK** (native)
- [x] Keep the **extractive fallback** as the zero-model default
- [x] Shared grounded prompt (citation + superseded rules) across all providers;
  LLM errors degrade to extractive rather than failing the request

### Embeddings
- [x] **OpenAI-compatible embeddings** adapter (OpenAI, Ollama) in `embeddings.py`
- [x] Existing `tfidf` / `local` / `voyage` backends still slot in (config-threaded)

### Config & UX
- [x] Unified config + auto-detect (base-url → openai; key → anthropic; else extractive);
  `REGRAG_LLM_*` / `REGRAG_EMBED_*` env vars; CLI prints the resolved backend
- [x] Graceful, clear errors (bad endpoint, unreachable server, bad response shape)

**Verification:** OpenAI-compatible LLM + embeddings verified end-to-end against a
local mock server; extractive path offline; unit tests in `tests/test_llm.py`
(12 tests pass). Ollama recipe documented in the README. (Native Ollama needs no
separate adapter — its `/v1` endpoint is OpenAI-compatible.)

**Exit criterion:** ✅ the same question is answered through an OpenAI-compatible
endpoint and offline via the fallback by changing only config; Anthropic path
wired behind the same interface.

---

## Phase 3 — BYO corpus & clone-and-run UX ✅ (complete, 2026-11-28)

**Goal:** anyone can point regrag at their own documents and run it in minutes.

- [x] Tolerant corpus loader: fenced markdown **or** plain `.md`/`.txt` folders,
  recursive, metadata derived from path/first-heading (`regrag.corpus`)
- [x] Generic importer incl. PDF (`regrag.sources.documents`) → `regrag ingest <dir>`
  (index builds in-memory on first query, so no separate build step needed)
- [x] Single config file: dependency-free `.env` auto-loader (`config.load_dotenv`)
- [x] Example configs: `examples/{local-ollama,openai,anthropic}.env`
- [x] Friendly CLI subcommands (`ask` / `ingest` / `info`), `--version`, bare-question shorthand
- [x] README "clone → configure → run in ~5 min"; FSMA stays the example
- [x] Eval sets overridable: `--gold` / `--traps` + `REGRAG_EVAL_*`; traps optional
- [x] Citation extraction generalised to any id format (non-digit BYO ids now cite)

**Exit criterion:** ✅ a new user clones, copies an example `.env` (or sets
`REGRAG_CORPUS_DIR`), ingests/points at their own folder, and asks a question —
verified on a plain-text BYO corpus. 17 tests pass.

---

## Phase 4 — Expand & harden the eval sets ✅ (complete, 2026-11-28)

**Goal:** eval sets large and adversarial enough that scores are informative.

- [x] Expanded corpus to 26 FSMA sections (resilient ingester: skips failed/repealed)
- [x] Grew golden Q&A to **40** (areas + dev/test split) + **6 traps** (superseded
  + precision/confusion) + **8 abstention** cases
- [x] **Abstention** metric (`evaluate_abstention`) + `false_abstention` guard on
  answers; precise meta-statement detector (not the word "not" in legal text)
- [x] Per-**area** and per-**split** retrieval breakdowns in the runner
- [x] Documented the annotation method (`evals/README.md`); dataset sanity test
  (keywords must appear in gold sections — fails CI on a typo)
- [x] Overridable `--abstention` set (+ `REGRAG_EVAL_ABSTENTION`)

**Exit criterion:** ✅ non-saturated, discriminating scores with CIs (recall@5
0.85, trap_pass 0.667, prohibition area weakest at 0.69, recall@1→@8 0.65→0.98),
abstention measured. 23 tests pass.

---

## Phase 5 — Retrieval quality ✅ (complete, 2026-11-28)

**Goal:** push retrieval past the lexical baseline where the data warrants it,
using the embedding backends Phase 2 made available.

- [x] BM25 retriever (pure numpy) + **hybrid** retrieval via Reciprocal Rank
  Fusion (scale-free) behind `retrieve.py`; `REGRAG_RETRIEVER=dense|bm25|hybrid`
- [x] Optional **LLM-as-reranker** (`regrag.rerank`, over the BYO provider;
  `REGRAG_RERANK=1`), degrades to base order on error
- [x] Ablation script (`scripts/ablate_retrieval.py`) with dev/test + CIs
- [x] Tuned chunk size/overlap → **500/100** (best MRR at equal recall)
- [x] Default set to **hybrid** + 500/100 based on the ablation

**Result (recall@5 / MRR, all 40):** dense-tfidf 0.850/0.738 → **hybrid-tfidf
0.875/0.806** (zero-dep) → **hybrid+MiniLM 0.925/0.817** (`REGRAG_EMBEDDER=local`).
Test-split recall 0.895 → 0.947. `prohibition` area 0.69 → 0.77.

**Exit criterion:** ✅ committed ablation justifies the default (hybrid, 500/100);
the winner beats tfidf on the held-out test slice. 29 tests pass.

---

## Phase 6 — Model comparison & answer quality (the BYO payoff) ✅ (complete, 2026-11-28)

**Goal:** let a user run *their* models through the evals and get a comparison.

- [x] `scripts/compare_models.py` sweeps a models list → side-by-side table with CIs
  (cites_gold, keyword_recall, groundedness, latency)
- [x] `TransformersProvider` (local HF models, no server/key) so real models run offline
- [x] LLM-judge (`evals/judge.py`) for correctness, any provider; `--judge` column
- [x] Judge trust-check: `scripts/validate_judge.py` vs hand-labelled subset
  (`evals/judge_labels.jsonl`) → agreement
- [x] Per-model **latency** reported; `REGRAG_MAX_TOKENS` + `REGRAG_JUDGE_*` config
- [x] "Which model?" finding written up (README) from a real 3-answerer sweep

**Result:** real sweep (extractive vs SmolLM2-360M vs 135M): tiny models score
highest on keyword_recall (0.71) yet **0.0** grounding/citation (they ignore the
cite format) — the eval catches what keyword overlap misses. Weak judge (360M)
agreement 0.50 → don't trust it.

**Exit criterion:** ✅ ≥2 models scored on the same corpus, side-by-side table
with CIs. 34 tests pass.

---

## Phase 7 — Packaging, docs & portfolio polish ✅ (complete, 2026-11-28)

**Goal:** make the repo trivial to adopt and legible to a hiring manager.

- [x] Clean install verified (`pip install -e .`); `python -m regrag` entry point
  (`__main__.py`) as the PATH-independent form; optional extras per backend; `Makefile`
- [x] README: demo transcript, architecture diagram, backend matrix, quickstarts,
  project layout, results scorecard (GIF/asciinema left as a nice-to-have)
- [x] `learning/` notes current (one per phase 0–7)
- [x] Design writeup (`docs/DESIGN.md`): evals-first + BYO + the trap-case idea
- [x] `CONTRIBUTING.md`; `LICENSE` (MIT code, OGL corpus) with the split spelled out
- [x] Polished the extractive snippet (skip mid-sentence overlap fragments)

**Exit criterion:** ✅ a stranger can clone, `pip install -e .`, run `python -m
regrag ask …` with no key, swap in their model via `.env`, and understand the
project from the README + `docs/DESIGN.md` in minutes. 34 tests pass.

---

## Optional phases (original "live URL" track — now optional)

- **Phase 8 (optional) — Local serving:** FastAPI `/ask` + minimal UI + Docker,
  runnable on the user's machine.
- **Phase 9 (optional) — CI eval-gating:** GitHub Actions runs lint + tests +
  the offline eval tier; fails on regressions below committed thresholds.
- **Phase 10 (optional) — Hosted demo + observability:** a public demo URL and a
  dashboard (local-first: traces, cost, latency, groundedness), for the
  portfolio "live URL" signal.

---

## Cross-cutting principles (apply in every phase)

- **BYO, no lock-in:** never hard-depend on one model/provider/corpus.
- **Local-first:** every feature must have a path that works offline, keyless.
- **Evals-first:** no retrieval/generation change ships without a before/after on
  the dev slice; the held-out test slice is scored but never tuned against.
- **Report `mean [95% CI]`**, never bare means — the sets are small.
- **Keep retrieval and answer metrics separate** so failures are diagnosable.
- **Superseded/deprecated-source safety is a tested behaviour.**
- **Never send personal data to third-party services** (e.g. in request headers).
