# Learning notes

Plain-language walkthroughs of this project, one file per phase (phases are
defined in `../tasks.md`). Each note has the same two-part shape:

1. **In plain terms (with an analogy)** — what the phase accomplished, explained
   as if to someone non-technical, using a running analogy.
2. **In technical terms** — the same thing again, but naming the real concepts,
   files, and trade-offs so you can connect the analogy back to the code.

The goal is understanding, not reference: read a note top-to-bottom and you
should be able to explain that phase to someone else.

## The running analogy

Across these notes the project is a **law firm's research desk**:

- The **corpus** is the firm's library of regulation.
- **Retrieval** is the clerk who runs to the shelves and pulls the few pages
  most likely to answer a question.
- **Generation** is the paralegal who reads those pages and writes a short,
  cited answer — never making things up, always pointing to the page.
- The **eval suite** is the senior partner who grades the clerk and the
  paralegal *separately*, and keeps planted trick questions to catch sloppy work.

## Index

- [Phase 0 — Scaffold & working local RAG](phase-0-scaffold.md) ✅
- [Phase 1 — Version control & real corpus ingestion](phase-1-ingestion.md) ✅
- [Phase 2 — Bring-your-own-model provider layer](phase-2-byo-model.md) ✅
- [Phase 3 — Bring-your-own corpus & clone-and-run UX](phase-3-byo-corpus.md) ✅
- [Phase 4 — Expanding & hardening the eval sets](phase-4-evals.md) ✅
- [Phase 5 — Retrieval quality (BM25, hybrid, rerank)](phase-5-retrieval.md) ✅
- [Phase 6 — Model comparison & the LLM judge](phase-6-model-comparison.md) ✅
- [Phase 7 — Packaging, docs & portfolio polish](phase-7-packaging.md) ✅
- _(a note is added here as each phase in `tasks.md` is completed)_
