"""Corpus ingestion entry point.

Phase 1 implemented real ingestion from legislation.gov.uk (Open Government
Licence, machine-readable CLML) rather than the FCA Handbook, which is a
JavaScript app over a private API and is copyright-encumbered for redistribution
in a public repo. See `regrag.sources.legislation` for the ingester and
`scripts/ingest_legislation.py` for the runnable slice.

This module is kept as the documented seam for adding further sources (e.g. a
real FCA Handbook ingester for local-only use, or SEC EDGAR): implement a source
under `regrag.sources` that writes the same metadata-fenced markdown the parser
in `regrag.corpus` expects, and nothing else in the pipeline changes.
"""

from __future__ import annotations

from pathlib import Path

from regrag.sources.legislation import FsmaIngester, SectionSpec


def ingest_fsma(out_dir: Path, cache_dir: Path, specs: list[SectionSpec]):
    """Convenience wrapper around the legislation.gov.uk ingester."""
    return FsmaIngester(out_dir=out_dir, cache_dir=cache_dir).ingest(specs)
