# regrag — Development Tasks

Phased build plan for the deployed, fully-evaluated FCA Handbook regulatory-RAG
assistant (project #2 in `plan.md`). Each phase builds on the previous one and
ends with a concrete **exit criterion** — don't start the next phase until the
current one's exit criterion is met.

**Target end state:** a live custom-domain URL serving the assistant, backed by a
real eval suite that gates CI, plus a live observability dashboard — the two
hiring signals the plan calls out (a real eval suite + a live deployed URL).

Legend: `[x]` done · `[ ]` todo · `[~]` in progress

---

## Phase 0 — Scaffold & working local RAG ✅ (complete, 2026-11-27)

**Goal:** an end-to-end local pipeline with a first-class, rerunnable eval suite.

- [x] Project skeleton: `pyproject.toml`, `requirements.txt`, `.env.example`, `.gitignore`
- [x] Synthetic FCA Handbook corpus (7 sections, incl. a superseded trap section)
- [x] Corpus parser + paragraph-aware chunker (`corpus.py`, `ingest.py`)
- [x] Pluggable embeddings: `tfidf` default, `local`/`voyage` optional (`embeddings.py`)
- [x] Hand-rolled cosine vector store with deterministic save/load (`store.py`)
- [x] Retrieval + grounded generation (Claude + offline extractive fallback)
- [x] End-to-end pipeline + CLI (one-shot + REPL)
- [x] Eval suite: retrieval / answers / traps scored separately, bootstrap CIs
- [x] `top_k` ablation + run persistence (`--write`)
- [x] 5 passing offline tests; results table committed to README

**Exit criterion:** ✅ `python -m evals.run_evals` and `pytest -q` both pass offline.

---

## Phase 1 — Version control & real corpus ingestion ✅ (complete, 2026-11-27)

**Goal:** replace the synthetic placeholder with real, redistributable regulatory
text so the eval numbers start meaning something.

**Decision:** the FCA Handbook turned out to be a JavaScript app over a private
API (blocked in this environment) and copyright-encumbered for a public repo, so
Phase 1 pivoted the corpus to **FSMA 2000 via legislation.gov.uk** — official,
machine-readable CLML, Open Government Licence, and it preserves the
superseded-source trap design (FSA → FCA). Same domain (UK financial regulation).

- [x] `git init`, first commit (Phase 0 scaffold)
- [ ] Push to a public GitHub repo _(pending: needs the user's GitHub account)_
- [x] Implement real ingestion: `regrag/sources/legislation.py`
  - [x] Polite crawl: generic (non-personal) User-Agent, on-disk cache, rate limit, retry/backoff
  - [x] One metadata-fenced `.md` per section, preserving exact section ids
  - [x] Capture `status` + `superseded_by` (repeal detection; as-enacted trap)
- [x] Scope the corpus to a coherent slice (regulator identity + FSMA Part II)
- [x] Re-run ingestion → index; confirmed 13 sections → 36 chunks, metadata clean
- [x] Spot-check sections against legislation.gov.uk (s.19, s.1/s.1A, …)
- [x] Rewrite gold/trap eval sets for FSMA; keep synthetic sample as test fixture

**Exit criterion:** ✅ the index is built from real FSMA 2000 text; `regrag.cli`
answers cite real section ids with working `source_url`s; the eval suite runs on
the real corpus and surfaces genuine (non-saturated) retrieval gaps.

---

## Phase 2 — Expand & harden the eval sets

**Goal:** eval sets large and adversarial enough that scores are informative, not
saturated.

- [ ] Grow golden Q&A to ≥50 questions across the ingested areas
- [ ] Grow trap set: superseded rules, near-duplicate sections, out-of-scope asks
  (questions the corpus genuinely can't answer → assistant must decline)
- [ ] Add an "abstention" metric: does the assistant correctly say "not in corpus"?
- [ ] Add per-area breakdowns to the runner (recall@k by Handbook block)
- [ ] Document the annotation method in `evals/README.md` (how gold was chosen)
- [ ] Freeze a held-out test slice; keep a separate dev slice for tuning

**Exit criterion:** eval sets show non-saturated, discriminating scores with
meaningful CIs; abstention cases are measured.

---

## Phase 3 — Retrieval quality

**Goal:** push retrieval past the lexical baseline where the data warrants it.

- [ ] Wire a dense backend end-to-end (`local` sentence-transformers first)
- [ ] Implement hybrid retrieval (lexical + dense fusion) behind `retrieve.py`
- [ ] Add a reranking pass (cross-encoder or Claude-as-reranker) as an option
- [ ] Ablate: tfidf vs dense vs hybrid vs hybrid+rerank — table in README
- [ ] Tune `chunk_size` / `chunk_overlap` against recall@k; record the sweep

**Exit criterion:** a committed ablation table justifies the chosen retrieval
config with CIs; the winner beats the tfidf baseline on the held-out slice.

---

## Phase 4 — Answer quality & LLM-judge

**Goal:** measure answer *correctness*, not just keyword overlap.

- [ ] Add an optional Claude LLM-judge for answer correctness (rubric-scored)
- [ ] Validate the judge against a human-labelled subset (agreement rate)
- [ ] Add groundedness-via-judge (does every claim trace to a cited source?)
- [ ] Tune the generation system prompt against the judge on the dev slice
- [ ] Report cost per eval run (tokens × price) in the runner output

**Exit criterion:** answer correctness is reported with CIs and a documented
judge-vs-human agreement number; prompt changes are justified by dev-slice gains.

---

## Phase 5 — Serving layer (API + minimal UI)

**Goal:** the pipeline behind an HTTP API and a thin UI, still runnable locally.

- [ ] FastAPI service: `/ask` (question → answer + citations + retrieved), `/health`
- [ ] Request/response schemas; stream tokens if using Claude
- [ ] Minimal web UI: question box, answer with clickable citations, source panel
- [ ] Surface superseded-source warnings prominently in the UI
- [ ] Containerise (`Dockerfile`); `docker run` serves locally
- [ ] Load the prebuilt on-disk index at startup (not rebuild per request)

**Exit criterion:** `docker run` serves a working UI locally; the API answers
with grounded citations.

---

## Phase 6 — CI & eval-gating

**Goal:** regressions can't merge.

- [ ] GitHub Actions: lint + `pytest` on every push/PR
- [ ] CI job runs `evals/run_evals.py` (offline tier) and fails below committed thresholds
- [ ] Store thresholds in a config file; fail if a metric's CI drops below floor
- [ ] Nightly (or on-demand) job runs the Claude-backed eval tier with a budget cap
- [ ] Publish the latest results table as a CI artifact / badge

**Exit criterion:** a PR that regresses retrieval or groundedness is blocked by CI.

---

## Phase 7 — Deployment to a live URL

**Goal:** the plan's headline — a live, custom-domain deployment.

- [ ] Choose host (Fly.io / Render / Railway / cloud run) and provision
- [ ] Deploy the container; wire a custom domain + HTTPS
- [ ] Secrets management for `ANTHROPIC_API_KEY`; rate limiting / abuse guard
- [ ] Cost controls: per-request token caps, caching of repeat questions
- [ ] Smoke test the live URL; add an uptime check

**Exit criterion:** the assistant is reachable at a public custom-domain URL and
answers correctly against the real corpus.

---

## Phase 8 — Observability dashboard

**Goal:** the second differentiator — live traces, cost, latency, groundedness.

- [ ] Instrument the pipeline (per-request: retrieval scores, tokens, latency, cost)
- [ ] Log groundedness + abstention per live request
- [ ] Trace backend (OpenTelemetry → a hosted tracing/obs tool, or self-hosted)
- [ ] Dashboard: cost/latency over time, groundedness distribution, top questions
- [ ] Link the dashboard (or a public read-only view) from the README + live site

**Exit criterion:** a live dashboard shows real traffic with cost, latency, and
groundedness; it's linked from the portfolio.

---

## Phase 9 — Portfolio polish

**Goal:** make the work legible to a hiring manager in 60 seconds.

- [ ] README: architecture diagram, live URL, dashboard link, headline eval table
- [ ] Short write-up / blog: the evals-first methodology and trap-case design
- [ ] Demo GIF or short screencast
- [ ] "What I'd do next" section (scaling, PRA handbook, multi-regulator)

**Exit criterion:** repo + live URL + dashboard tell a complete, credible story
without the reader running anything.

---

## Cross-cutting principles (apply in every phase)

- **Evals-first:** no retrieval/generation change ships without a before/after on
  the dev slice; the held-out test slice is scored but never tuned against.
- **Report `mean [95% CI]`**, never bare means — the sets are small.
- **Keep retrieval and answer metrics separate** so failures are diagnosable.
- **Superseded/deprecated-source safety is a tested behaviour**, not a nicety.
- **Spend is visible:** every Claude-backed run reports its token cost.
