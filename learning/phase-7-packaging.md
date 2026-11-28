# Phase 7 — Packaging, docs & portfolio polish

> What this phase did: no new capability — it made the firm **easy to walk into**.
> A clear sign over the door, a one-page "how we work," a lobby map, a licence on
> the wall, and a front desk that works no matter which entrance you use. The goal:
> a stranger understands and runs the place in minutes.

---

## Part 1 — In plain terms (the law firm analogy)

Everything worked, but a newcomer still had to poke around to figure out how to
use it. Phase 7 is the "open to the public" pass.

- **A working front door from any entrance.** The firm had a nice front door
  (`regrag`), but on some buildings that door is round the back and hard to find
  (the installed command wasn't on every system's PATH). So we added a second
  entrance that always works: `python -m regrag`. Same lobby, guaranteed to open.

- **A window display (demo).** The very top of the README now shows a real
  example — ask whether the old regulator still applies, and the firm answers
  *and* warns you the old rule is superseded. One glance tells you what the place
  is for.

- **A lobby map (project layout).** A short tree showing where everything lives —
  the pipeline, the exams, the scripts, the example library — so you're not lost.

- **A one-page "how we work" (design notes).** `docs/DESIGN.md` explains the three
  ideas the whole firm rests on: measure everything (evals-first), bring your own
  staff and books (BYO), and never cite a repealed rule (the trap). This is the
  page a hiring manager actually reads.

- **House rules and a licence.** A short contributor guide (how to set up, run the
  tests, add a new model or corpus) and a licence on the wall — the firm's *code*
  is free to reuse (MIT); the *example law books* carry the government's licence
  (OGL), and we say so explicitly so nobody mixes them up.

- **A tidier receptionist.** We fixed a small cosmetic wart: the free stand-in
  sometimes started an answer mid-sentence (an artefact of how pages were cut). Now
  it begins at a real sentence, so the window display looks clean.

**Where Phase 7 leaves us:** the project is not just working but *legible* — clone
it, run one command with no account, read two pages, and you get it. That's the
difference between "a repo" and "a portfolio piece."

---

## Part 2 — In technical terms

### Install & entry points

- `pip install -e .` verified against the `pyproject.toml` metadata; the package
  imports with no `PYTHONPATH`. Optional extras are split per backend
  (`[dev]`, `[local-llm]`, `[local-embeddings]`, `[pdf]`, `[voyage]`).
- Added **`src/regrag/__main__.py`** so `python -m regrag …` runs the CLI — the
  PATH-independent equivalent of the `regrag` console script (the installed script
  isn't always on `PATH`, e.g. user-site installs on Windows). README leads with
  `regrag` and notes `python -m regrag` as the fallback.
- A **`Makefile`** wraps the common flows (`install`, `test`, `ask`, `eval`,
  `ablate`, `compare`, `judge`, `ingest`).

### Docs

- **`docs/DESIGN.md`** — the rationale writeup: evals-first (separate
  retrieval/answer scoring, frozen test split, CI dataset validation,
  bootstrap CIs), BYO/local-first (one `complete()` interface, fail-soft provider
  selection, keyless paths), and the superseded-source trap (the FSA→FCA
  supersession as a tested trust behaviour). Includes the lesson about
  retriever-agnostic confidence (the RRF-scale abstention bug).
- **`CONTRIBUTING.md`** — setup, the evals-first ground rules, and the extension
  points (add a provider / embedder / retriever / corpus source).
- **`LICENSE`** — MIT for the code, with an explicit carve-out that
  `data/fsma2000/` is Open Government Licence v3.0.
- **README** — added a top-of-file demo transcript, a project-layout tree, and a
  License & docs section linking DESIGN / learning / CONTRIBUTING; refreshed the
  roadmap and backend matrix.

### A small quality fix

`generate._clean_snippet` now picks the first paragraph that starts like a real
sentence (capital or digit), skipping the mid-sentence overlap fragment a 500-char
chunk can begin with — so extractive answers (and the README demo) read cleanly.
Covered by the existing generation tests; **34 tests pass.**

### Key takeaways

- **Legibility is a feature.** The gap between "works" and "a stranger gets it in
  minutes" is docs, a demo, a layout map, and a licence — not more code.
- **Offer a PATH-independent entry point** (`python -m pkg`) so "it doesn't run"
  never greets a new user.
- **State your licences precisely** when code and bundled data differ.
- **A one-page design rationale** is the highest-leverage doc for a reviewer.
