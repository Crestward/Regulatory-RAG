# Corpus — FSMA 2000 (legislation.gov.uk)

A scoped slice of the **Financial Services and Markets Act 2000** (c. 8),
ingested from [legislation.gov.uk](https://www.legislation.gov.uk/ukpga/2000/8)
by `scripts/ingest_legislation.py`.

Unlike the FCA Handbook (a JavaScript app over a private API, and
copyright-encumbered for redistribution), legislation.gov.uk publishes the
statute book as machine-readable CLML XML under the **Open Government Licence
v3.0**, so this real regulatory text can be committed to a public repo with
attribution.

## Attribution / licence

> Contains public sector information licensed under the Open Government Licence
> v3.0 — <https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/>.
> Source: legislation.gov.uk. Revised ("current") text is point-in-time and may
> not reflect the very latest amendments; this corpus is for demonstration and
> is not legal advice.

## What's here

The regulator-identity sections (s.1A FCA, s.1B FCA duties, s.2A PRA) and
Part II — Regulated and Prohibited Activities (s.19–s.30). Plus a deliberate
**superseded source** for the trap evals: s.1 *as originally enacted* named the
Financial Services Authority, which was renamed/replaced by the Financial
Conduct Authority in s.1A from 1 April 2013.

File format is the same metadata-fenced markdown the pipeline parses everywhere
(see `../../tests/fixtures/fca_sample/README.md` for the field reference).

## Regenerating

```bash
python scripts/ingest_legislation.py   # responses cached under .cache/legislation/
```

Edit the `CURRENT` / `ENACTED_TRAPS` lists in that script to widen the slice.
