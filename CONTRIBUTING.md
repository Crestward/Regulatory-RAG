# Contributing to regrag

Thanks for taking a look. regrag is a small, auditable, **evals-first** RAG
pipeline — contributions should keep it that way.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e '.[dev]'
pytest -q
```

Everything runs offline by default (tfidf retrieval + extractive answerer), so
you need no API keys to develop or run the tests.

## Running the project

```bash
python -m regrag ask "What is the general prohibition under FSMA 2000?"
python -m regrag info
python -m evals.run_evals
python scripts/ablate_retrieval.py
python scripts/compare_models.py
```

## Ground rules

- **Evals-first.** Any change to retrieval or generation must come with a
  before/after on the dev split (`python -m evals.run_evals`). The held-out
  `test` split is scored but **never tuned against**.
- **Report `mean [95% CI]`**, never bare means — the eval sets are small.
- **No lock-in / local-first.** Don't hard-depend on one model, provider, or
  corpus; every feature needs a path that works offline with no key.
- **Keep secrets out of config and git** — read them from the environment.
- **Add a test.** New metrics, retrievers, providers, or parsing get a unit test
  (see `tests/`); network pieces are tested against a local mock, not the internet.

## Adding things

- **A model provider** → implement the `complete(...)` contract in
  `src/regrag/llm.py` and wire it into `build_provider`.
- **An embeddings backend** → add to `src/regrag/embeddings.py` (`build_embedder`).
- **A retriever** → implement `retrieve(query, top_k)` in `src/regrag/retrieve.py`
  and add it to `build_retriever`.
- **A corpus source** → add under `src/regrag/sources/` and write metadata-fenced
  markdown that `regrag.corpus` already parses.

## Style

Match the surrounding code: type hints, short docstrings that say *why*, standard
library over new dependencies where reasonable. Run `pytest -q` before opening a PR.
