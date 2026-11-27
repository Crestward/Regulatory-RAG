"""Load the corpus: parse the metadata-fenced markdown files into Documents."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator


@dataclass(frozen=True)
class Document:
    """One Handbook section, with its metadata and body text."""

    section_id: str
    title: str
    status: str                 # "in_force" | "superseded"
    text: str
    source_url: str
    effective_date: str = ""
    superseded_by: str = ""
    path: str = ""

    @property
    def is_current(self) -> bool:
        return self.status == "in_force"


def _parse_front_matter(raw: str) -> tuple[dict[str, str], str]:
    """Split a `---`-fenced metadata block from the body. Returns (meta, body)."""
    if not raw.startswith("---"):
        return {}, raw.strip()
    parts = raw.split("---", 2)
    if len(parts) < 3:
        return {}, raw.strip()
    _, front, body = parts
    meta: dict[str, str] = {}
    for line in front.splitlines():
        line = line.strip()
        if not line or ":" not in line:
            continue
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta, body.strip()


def load_documents(corpus_dir: Path) -> list[Document]:
    """Load every `*.md` section file (skipping the directory README)."""
    docs: list[Document] = []
    for path in sorted(corpus_dir.glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        meta, body = _parse_front_matter(path.read_text(encoding="utf-8"))
        if "section_id" not in meta:
            # Not a section file; skip rather than guess.
            continue
        docs.append(
            Document(
                section_id=meta["section_id"],
                title=meta.get("title", meta["section_id"]),
                status=meta.get("status", "in_force"),
                text=body,
                source_url=meta.get("source_url", ""),
                effective_date=meta.get("effective_date", ""),
                superseded_by=meta.get("superseded_by", ""),
                path=str(path.relative_to(corpus_dir)),
            )
        )
    if not docs:
        raise FileNotFoundError(
            f"No section files found in {corpus_dir}. "
            "Expected metadata-fenced markdown (see data/fca_handbook/README.md)."
        )
    return docs
