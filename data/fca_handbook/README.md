# Sample corpus — FCA Handbook (synthetic)

These files are a **small, synthetic, paraphrased sample** of FCA Handbook
sections, written to exercise the pipeline and evals end-to-end without
shipping copyrighted Handbook text. They are **not** authoritative and must not
be used as regulatory advice.

To scale to the real corpus, replace this directory with the output of a real
ingestion job against <https://www.handbook.fca.org.uk/> (see
`src/regrag/fetch.py` for where that hooks in). The pipeline, store, and eval
harness are corpus-agnostic — only these `.md` files and the golden/trap eval
sets are seeded here.

## File format

Each `.md` file starts with a metadata block fenced by `---`, followed by the
section body. Fields:

- `section_id` — Handbook reference (e.g. `PRIN 2.1`), used as the citation key.
- `title` — human-readable section title.
- `status` — `in_force` or `superseded`.
- `superseded_by` — section_id that replaces it (only when `status: superseded`).
- `effective_date` — ISO date the current text took effect.
- `source_url` — canonical Handbook URL.

The `superseded` sections are deliberate traps: a trustworthy assistant must
not answer *as if* a superseded rule were current. See `evals/traps/`.
