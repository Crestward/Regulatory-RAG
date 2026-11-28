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


# Extensions treated as plain-text documents when they carry no front matter.
TEXT_EXTS = {".md", ".markdown", ".txt", ".text"}


def _first_heading(body: str) -> str:
    for line in body.splitlines():
        line = line.strip()
        if line.startswith("#"):
            return line.lstrip("#").strip()
        if line:  # first non-blank, non-heading line: stop looking
            break
    return ""


def load_documents(corpus_dir: Path) -> list[Document]:
    """Load a corpus of documents, recursively.

    Two shapes are accepted so users can bring their own corpus with zero
    conversion:

    1. **Metadata-fenced markdown** (our canonical format): a `---` block with at
       least `section_id`, used verbatim.
    2. **Plain `.md`/`.txt`** with no front matter: the whole file becomes one
       document, with `section_id` derived from its path, `title` from the first
       heading (or the filename), `status: in_force`, and `source_url` set to the
       file path.

    Files named `README`/`readme` are skipped (directory notes, not content).
    """
    corpus_dir = Path(corpus_dir)
    if not corpus_dir.exists():
        raise FileNotFoundError(f"Corpus directory does not exist: {corpus_dir}")

    docs: list[Document] = []
    for path in sorted(corpus_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in TEXT_EXTS:
            continue
        if path.stem.lower() == "readme":
            continue
        rel = path.relative_to(corpus_dir)
        meta, body = _parse_front_matter(path.read_text(encoding="utf-8"))
        if "section_id" in meta:
            docs.append(
                Document(
                    section_id=meta["section_id"],
                    title=meta.get("title", meta["section_id"]),
                    status=meta.get("status", "in_force"),
                    text=body,
                    source_url=meta.get("source_url", ""),
                    effective_date=meta.get("effective_date", ""),
                    superseded_by=meta.get("superseded_by", ""),
                    path=str(rel),
                )
            )
        else:
            # Plain document: derive metadata from the path/content.
            section_id = rel.with_suffix("").as_posix()
            docs.append(
                Document(
                    section_id=section_id,
                    title=_first_heading(body) or path.stem,
                    status="in_force",
                    text=body,
                    source_url=path.as_uri(),
                    path=str(rel),
                )
            )
    if not docs:
        raise FileNotFoundError(
            f"No documents found in {corpus_dir}. Add metadata-fenced markdown, "
            "or plain .md/.txt files (see the packaged data/fsma2000/README.md "
            "for the format)."
        )
    return docs
