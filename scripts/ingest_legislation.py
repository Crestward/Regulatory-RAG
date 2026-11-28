"""Ingest a scoped slice of FSMA 2000 from legislation.gov.uk into the packaged
example corpus (src/regrag/data/fsma2000/).

    python scripts/ingest_legislation.py

Fetches a coherent, interrelated slice: the regulator-identity sections and
Part II (Regulated and Prohibited Activities). Repealed-and-empty current
sections are skipped automatically; the as-enacted s.1 (Financial Services
Authority) is ingested deliberately as a superseded source whose replacement is
s.1A (Financial Conduct Authority) — a real, dated supersession used by the
trap evals.

Responses are cached under .cache/legislation/ so re-runs don't re-hit the
server. Content is OGL v3.0 and committable with attribution.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from regrag.sources.legislation import FsmaIngester, SectionSpec

# Current (revised, in-force) sections — a coherent slice for Q&A, across themes:
#   regulator identity & objectives, the general prohibition & its consequences,
#   financial promotion, authorisation/permission, and approved persons.
CURRENT = [
    # Regulator identity & statutory objectives
    "1A", "1B", "1C", "1D", "1E", "1F", "2A", "2B", "2C", "3B",
    # Part II — regulated & prohibited activities and their consequences
    "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "30",
    # Authorisation, permission, representatives, approved persons
    "31", "39", "40", "55A", "59",
]

# Deliberate superseded source: the Act as originally enacted named the FSA in
# s.1; it was replaced by the FCA in s.1A from 1 April 2013.
ENACTED_TRAPS = [SectionSpec("1", mode="enacted", superseded_by="FSMA 2000 s.1A")]


def main() -> int:
    out_dir = ROOT / "src" / "regrag" / "data" / "fsma2000"
    cache_dir = ROOT / ".cache" / "legislation"
    ingester = FsmaIngester(out_dir=out_dir, cache_dir=cache_dir)

    specs = [SectionSpec(n, "current") for n in CURRENT] + ENACTED_TRAPS
    results = ingester.ingest(specs)

    kept = [r for r in results if r.status in ("in_force", "superseded")]
    skipped = [r for r in results if r.status == "skipped-repealed"]
    errored = [r for r in results if r.status.startswith("error")]
    print(f"Ingested {len(kept)} sections into {out_dir} "
          f"({len(skipped)} repealed skipped, {len(errored)} errored):")
    for r in kept:
        print(f"  {r.status:<11} {r.section_id}")
    if skipped:
        print("Skipped (repealed/empty):", ", ".join(r.section_id for r in skipped))
    if errored:
        print("Errored (retry later):", ", ".join(f"{r.section_id} [{r.status}]" for r in errored))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
