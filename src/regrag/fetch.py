"""Placeholder for real FCA Handbook ingestion.

The scaffold ships a small synthetic corpus (data/fca_handbook/) so everything
runs offline. To scale to the real Handbook, implement `fetch_handbook()` to
crawl https://www.handbook.fca.org.uk/ and write one metadata-fenced markdown
file per section in the same format the parser expects (see
data/fca_handbook/README.md). Nothing else in the pipeline needs to change —
corpus.py, ingest.py, the store, and the eval harness are all corpus-agnostic.

Implementation notes for later:
- The Handbook exposes stable per-section URLs; respect robots.txt and rate limits.
- Capture `status` (in force vs. deleted/superseded) and `superseded_by` from the
  Handbook's own change markers so the trap evals keep working on real data.
- Preserve section ids exactly (e.g. "COBS 9A.2.1R") — they are the citation keys.
"""

from __future__ import annotations

from pathlib import Path


def fetch_handbook(out_dir: Path) -> int:  # pragma: no cover - not implemented
    raise NotImplementedError(
        "Real Handbook ingestion is not implemented in the scaffold. "
        "See this module's docstring for the contract to fill in."
    )
