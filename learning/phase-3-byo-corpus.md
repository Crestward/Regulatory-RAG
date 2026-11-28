# Phase 3 — Bring-your-own corpus & clone-and-run UX

> What this phase did: made the firm **portable**. Someone can now clone the whole
> operation, point it at *their own* shelves of documents, pick their own
> paralegal with one settings card, and be asking questions in a few minutes —
> without reading a line of our source code.

---

## Part 1 — In plain terms (the law firm analogy)

We'd built a capable firm, but it was still *our* firm, wired for *our* library
(FSMA) and configured by people who knew where everything was. Phase 3 turns it
into a **franchise kit**: hand someone the box and they can open their own branch.

### Any shelves, not just ours

Before, the library only accepted books in our exact in-house filing format
(the metadata-fenced files). That's a lot to ask of a newcomer. Now the clerk
will happily shelve **plain documents** — ordinary `.md` and `.txt` files, even
in nested folders — and figure out reasonable labels on its own (a title from
the first heading, an id from the filename). You just say "the library is that
folder over there," and it works.

For messier material — a pile of **PDFs**, say — there's a one-command intake
desk (`regrag ingest`) that reads them, pulls out the text, and files them in the
firm's clean format. Either way, you bring your documents; the firm adapts to
them, not the other way around.

### One settings card

Choosing your paralegal (the model) and your filing clerk (the embeddings) used
to mean knowing a handful of environment switches. Now there's **one settings
card** — a `.env` file — that the firm reads automatically on startup. We even
ship three **filled-in example cards** you can copy: one for a model on your own
computer, one for a cloud service, one for Claude. Copy, tweak one line, done.

### A proper front desk

The firm now has a tidy **front desk** with clearly-labelled services instead of
one catch-all door:

- `regrag ask "…"` — ask a question (or just `regrag "…"`).
- `regrag ingest ./my-docs` — bring in a folder of documents.
- `regrag info` — "who did you hire, which library are you using, how many
  documents are on the shelves?"
- `regrag --version`.

### Grading your own work

The senior partner's exam was written around *our* library. A franchisee has
different books, so they can hand the partner **their own exam** (their own
question set) with one flag — and if they don't have trick questions yet, the
partner just skips that part instead of complaining.

### One small fix that mattered

Our citation-reader used to assume every reference had a number in it (because
legal sections do: "s.19"). A franchisee's documents might be labelled "refunds"
or "support" — no numbers. We taught the reader to recognise a citation if it
matches any real document on the shelves, numbers or not, while still catching
made-up references. So citations work for *any* library now.

**Where Phase 3 leaves us:** a genuinely clone-and-run kit. Bring your own
documents, your own model, your own exam; copy one settings card; use a clean
front desk — and you're running your own branch in minutes.

---

## Part 2 — In technical terms

### Tolerant corpus loading (`regrag/corpus.py`)

`load_documents` now walks the corpus dir **recursively** (`rglob`) and accepts
two shapes:

1. **Metadata-fenced markdown** (canonical) — a `---` block with `section_id`,
   used verbatim.
2. **Plain `.md`/`.txt`** with no front matter — the whole file becomes one
   `Document`: `section_id` from the path (`guides/support`), `title` from the
   first heading (or filename), `status: in_force`, `source_url` = the file URI.

`README`-named files are skipped (directory notes, not content). Result: a user
can set `REGRAG_CORPUS_DIR=./my-docs` and query immediately, zero conversion.

### Generic importer (`regrag/sources/documents.py`)

`import_folder(src, out, include_pdf=True)` normalises a folder into clean
metadata-fenced markdown — the path that adds **PDF** support (via optional
`pypdf`) and gives documents explicit, editable metadata. Surfaced as
`regrag ingest <dir> --out <dir>`. No forced index build: `load_pipeline` builds
in memory on first query, so "ingest then ask" just works.

### Dependency-free `.env` loader (`config.load_dotenv`)

A ~15-line loader reads `KEY=VALUE` lines from `.env` (cwd, then project root)
into the environment **without overriding** already-set vars, runs once, and is
called at the top of `Config.from_env()`. No `python-dotenv` dependency. Ships
with three copyable configs under `examples/`.

### CLI with subcommands (`regrag/cli.py`)

`argparse` subparsers: `ask` (positional question or REPL; `--top-k`, `--disk`),
`ingest` (`src`, `--out`, `--no-pdf`), `info` (resolved provider/model/embedder/
corpus + section & chunk counts), plus `--version`. A pre-dispatch shim keeps the
**bare-question shorthand** (`regrag "…"` → `ask`). The `regrag` entry point comes
from `pyproject.toml` `[project.scripts]`.

### Overridable evals (`evals/run_evals.py`)

`--gold` / `--traps` flags (and `REGRAG_EVAL_GOLD` / `REGRAG_EVAL_TRAPS`) let a
BYO-corpus user bring their own sets; a missing trap file is skipped gracefully
rather than erroring.

### Corpus-agnostic citations (`pipeline._extract_citations`)

A bracketed token now counts as a citation if it **matches a known section id**
(any format, digits or not) *or* is digit-bearing (to still catch hallucinated
refs like `[FSMA 2000 s.99]` that match nothing). Non-matching tokens are kept so
they lower groundedness. This is what makes `[refunds]` / `[guides/support]` work
as real citations on a BYO corpus.

### Verification

On a throwaway plain-text corpus (`refunds.md` + `guides/support.txt`):
`regrag info` reported 2 sections, and `regrag ask` answered with `[refunds]` /
`[guides/support]` citations. `regrag ingest` round-tripped a folder into fenced
markdown that re-loads cleanly. New tests in `tests/test_corpus.py` cover the
tolerant loader, the README skip, the empty-corpus error, and the importer —
**17 tests pass**; the FSMA evals are unchanged.

### Key takeaways

- **Meet users where their data is.** Accepting plain folders (not just a bespoke
  format) removes the biggest adoption barrier for a clone-and-run tool.
- **Config as a file, loaded automatically**, beats remembering env switches —
  and a tiny loader avoids a dependency.
- **A clear command surface** (`ask`/`ingest`/`info`) plus `info` for "what's my
  setup?" makes the tool legible without reading code.
- **Generalise assumptions baked in by the first corpus** (here: "ids contain
  digits") the moment the product becomes BYO.
