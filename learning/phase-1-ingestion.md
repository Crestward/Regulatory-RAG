# Phase 1 — Version control & real corpus ingestion

> What this phase did: put the project under version control, then threw out the
> stand-in library and stocked the shelves with **real law** — a slice of the
> Financial Services and Markets Act 2000, fetched from the UK government's
> official legislation service. The grades immediately got more honest.

---

## Part 1 — In plain terms (the law firm analogy)

In Phase 0 we built the whole research desk but stocked it with a **stand-in
library**: short, rewritten summaries we wrote ourselves. Good enough to prove
the desk worked, but nobody would trust a firm whose "library" was made up.
Phase 1 is about two things: keeping a proper logbook, and getting real books on
the shelves.

### Keeping a logbook (version control)

Before changing anything, we started a **logbook** for the project (this is what
"git" is). From now on every meaningful change is written down as a dated entry
you can look back on, compare, or undo. The first entry records the finished
Phase 0 desk. A logbook is non-negotiable for real work — it's how you prove what
changed, when, and why.

### Getting real books — and a surprise

We tried to stock the **actual FCA rulebook** (the Handbook). Two problems turned
up, and they're worth understanding because they're exactly the kind of thing
that derails real projects:

1. **The rulebook's "building" was a locked display case.** The FCA's website
   doesn't hand you the text — it's a slick app that fetches the words from a
   back room you're not allowed into. Our environment's security guard even
   physically blocked the door to that back room. You can *look* at the rulebook
   in a browser, but you can't get clean copies to shelve.
2. **Copyright.** Even if we could copy it, the Handbook's text isn't ours to
   republish in a public portfolio. Putting it on display could get the firm in
   trouble.

So we made a **deliberate, documented decision**: switch to a library we're
actually allowed to copy and display. The UK government runs an official service
— legislation.gov.uk — that hands out the **real statute book** in a clean,
machine-readable form, and explicitly *licenses* you to reuse it as long as you
credit them. We stocked a coherent section of the **Financial Services and
Markets Act 2000** — the law that created the whole UK financial-regulation
system and named its regulators. Same subject area (UK financial regulation),
real text, and legal to share.

### The trap got *better*, not lost

Phase 0's cleverest feature was the planted "SUPERSEDED" card. We worried the
switch would lose it — but the statute book gave us a **real, famous version of
the same trap**. When the Act was written in 2000 it named the "Financial
Services Authority" as the regulator. In 2013 the FSA was abolished and replaced
by the "Financial Conduct Authority." The government's service lets us pull
**both** the original 2000 wording *and* the current wording. So we shelved the
original FSA text, clearly stamped "SUPERSEDED — replaced by the FCA," right next
to the current FCA text. Now the trap isn't something we invented; it's a genuine
piece of legal history, and a good assistant must not tell you the FSA still runs
things.

### Honest grades at last

With a real, tidy-but-not-trivial library, the senior partner's grades stopped
being suspiciously perfect:

- The clerk now **misses one question**: asked about the *criminal penalties* for
  breaking the rules, it fails to grab the right section — because that section
  talks about "imprisonment" and "fines," never the word "penalties." The clerk
  only knows how to match words, so when the question and the answer use different
  words for the same idea, it whiffs. (Fixing that is a later phase: teaching the
  clerk about *meaning*, not just words.)
- The cheap stand-in paralegal **fails one trick question** — a deliberately
  twisty one about "section 1 as originally enacted."

These aren't bugs. They're the system honestly telling us where it's weak — which
is the entire reason we built a grader. A firm that only ever scores 100% isn't
being tested hard enough.

**Where Phase 1 leaves us:** a logbook is running, the shelves hold real,
properly-licensed law, the planted trap is now a true piece of regulatory
history, and the grades point at real weaknesses for the next phases to fix.

---

## Part 2 — In technical terms

### Version control

`git init` + a first commit captured the Phase 0 scaffold; a `.gitattributes`
normalises line endings (LF in-repo) to avoid CRLF churn on Windows. Pushing to a
public GitHub remote is the one remaining Phase 1 task — it needs the user's
GitHub account, so it's deferred rather than guessed.

### Why not the FCA Handbook (the real blocker)

- `handbook.fca.org.uk` is an **Angular single-page application**: every route
  returns the same empty app shell, and the rule text is loaded client-side via
  XHR from a backend (`public-prod-api.azurewebsites.net`). A plain HTTP crawler
  gets no content.
- That backend was **blocked by the environment's security classifier**
  ("Unauthorized Access") — correctly; it's an undocumented internal API.
- The Handbook text is **FCA copyright**, so committing it verbatim to a public
  repo is not defensible. (This is why Phase 0 shipped *synthetic* text.)

The right engineering move was to surface this and pick a source that is
**official, machine-readable, and redistributable** — not to scrape around the
block.

### The source we used: legislation.gov.uk

- Official UK government statute service. Each provision is available as **CLML
  XML** at a stable URL (`.../ukpga/2000/8/section/19/data.xml`), plus an
  **as-enacted** variant (`.../section/1/enacted/data.xml`).
- Licensed under the **Open Government Licence v3.0** — reusable with
  attribution, so the corpus is committed with an OGL notice in every file and a
  corpus `README`.

### The ingester (`regrag/sources/legislation.py`)

- **`LegislationClient`** — a polite, cached HTTP client:
  - Generic `User-Agent` with **no personal data** (an early mistake — putting the
    user's email in the header — was caught by the sensitivity classifier and
    fixed; never send personal info to third-party services).
  - On-disk response cache keyed by URL hash (`.cache/legislation/`), so re-runs
    don't re-hit the server.
  - Minimum inter-request interval + retry-with-exponential-backoff on 429/5xx.
- **CLML parsing** with `xml.etree.ElementTree` under the legislation namespace:
  - Body text = all `<Text>` descendants **of the section's `<P1>` element**
    joined into paragraphs. Scoping to the `<P1>` (not the whole document) is what
    keeps the separate `<Commentaries>` block — the "S. 19(1) modified by S.I. …"
    amendment notes — *out* of the body.
  - Title from the section group's `<Title>`; effective date = the nearest
    `RestrictStartDate` walking up the ancestor chain (the real in-force date,
    e.g. s.19 → 2019-03-01), not the document snapshot date.
  - **Repeal detection:** a repealed provision's revised text renders as a run of
    dots; once dots/spaces are stripped it's empty → `status: superseded`, and
    such current sections are skipped from the corpus.
- **The trap:** s.1 is fetched in `enacted` mode and written with
  `status: superseded`, `superseded_by: FSMA 2000 s.1A`. Output is the same
  metadata-fenced markdown `regrag.corpus` already parses, so **nothing downstream
  changed**.
- **`scripts/ingest_legislation.py`** defines the scoped slice (regulator
  identity s.1A/s.1B/s.2A + Part II s.19–s.30, plus the enacted-s.1 trap) and
  writes `data/fsma2000/` → **13 sections, 36 chunks**.

### Downstream changes

- **`Config`**: default `corpus_dir` → `data/fsma2000`; new `REGRAG_CORPUS_DIR`
  env override so any markdown corpus can be targeted.
- **Test fixture:** the Phase 0 synthetic sample moved to
  `tests/fixtures/fca_sample/` (via `git mv`, preserving history) and tests now
  pin to it with an explicit `Config(corpus_dir=...)` — so tests are stable
  regardless of the default corpus.
- **Citation extraction** was generalised in `pipeline.py`: instead of a
  Handbook-specific regex, it now pulls any bracketed, digit-bearing token and
  **canonicalises it against the known section ids** (normalised exact match).
  A citation matching nothing retrieved stays verbatim, so it correctly counts
  *against* groundedness — hallucinated citations are still caught, across any
  corpus's id format.
- **Eval sets rewritten** (`evals/golden/qa.jsonl`, `evals/traps/traps.jsonl`)
  for FSMA content, with the FSA→FCA supersession as the trap trio.

### What the new numbers mean

| area | before (synthetic) | after (FSMA) |
|------|--------------------|--------------|
| retrieval recall@5 | 1.000 | 0.900 |
| trap_pass | 1.000 | 0.667 |
| ablation recall@1→@8 | saturated at 1.0 | 0.800 → 1.000 |

The drop is *progress*: the eval now discriminates. `g02` ("criminal penalties")
is a true **lexical-gap** miss — a vocabulary mismatch TF-IDF can't bridge, which
motivates dense/hybrid retrieval in Phase 3. The failed trap (`t03`) is an
adversarial phrasing whose gold section isn't retrieved, so the answer can't cite
it — a retrieval miss surfacing as an answer failure, exactly the separation of
concerns the harness is designed to expose.

### Key takeaways

- **Pick data sources for legality and machine-readability, not just relevance** —
  a blocked/copyrighted source is a dead end; surface it and pivot deliberately.
- **Never leak personal data into third-party request headers.**
- **Politeness is part of ingestion:** declared UA, caching, rate limiting,
  backoff.
- **Parsing real documents means excluding the metadata** (here, amendment
  commentary) that isn't the content.
- **Honest eval numbers go *down* when the data gets real** — that's the signal
  working.
