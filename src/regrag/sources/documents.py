"""Import an arbitrary folder of documents into the corpus format.

For `.md`/`.txt` you usually don't need this — `regrag.corpus.load_documents`
reads plain text folders directly. Use this to:

- pull **PDF** text into the corpus (needs `pypdf`), and/or
- normalise a messy folder into stable metadata-fenced markdown with explicit
  `section_id` / `title` / `source_url` you can edit.

Output is one metadata-fenced `.md` per source file, ready for the pipeline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

TEXT_EXTS = {".md", ".markdown", ".txt", ".text"}


@dataclass(frozen=True)
class ImportResult:
    section_id: str
    path: Path


def _slug(rel: Path) -> str:
    stem = rel.with_suffix("").as_posix()
    return re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-") or "doc"


def _first_heading(body: str) -> str:
    for line in body.splitlines():
        s = line.strip()
        if s.startswith("#"):
            return s.lstrip("#").strip()
        if s:
            break
    return ""


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - optional dep
        raise ImportError(
            f"Reading {path.name} needs pypdf: pip install pypdf"
        ) from exc
    reader = PdfReader(str(path))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n\n".join(p for p in pages if p)


def _render(section_id: str, title: str, source_url: str, body: str) -> str:
    return "\n".join([
        "---",
        f"section_id: {section_id}",
        f"title: {title}",
        "status: in_force",
        f"source_url: {source_url}",
        "---",
        "",
        body.strip(),
        "",
    ])


def import_folder(src: Path, out: Path, *, include_pdf: bool = True) -> list[ImportResult]:
    """Convert every supported file under `src` into corpus markdown in `out`."""
    src, out = Path(src), Path(out)
    if not src.exists():
        raise FileNotFoundError(f"Source folder does not exist: {src}")
    out.mkdir(parents=True, exist_ok=True)

    exts = set(TEXT_EXTS) | ({".pdf"} if include_pdf else set())
    results: list[ImportResult] = []
    for path in sorted(src.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in exts:
            continue
        if path.stem.lower() == "readme":
            continue
        rel = path.relative_to(src)
        if path.suffix.lower() == ".pdf":
            body = _read_pdf(path)
        else:
            body = path.read_text(encoding="utf-8", errors="replace")
            # If it already has front matter, keep the file as-is downstream;
            # still re-emit normalised so section_id/title are explicit.
            body = re.sub(r"^---.*?---\s*", "", body, count=1, flags=re.S)
        if not body.strip():
            continue
        section_id = _slug(rel)
        title = _first_heading(body) or path.stem
        dest = out / f"{section_id}.md"
        dest.write_text(_render(section_id, title, path.as_uri(), body), encoding="utf-8")
        results.append(ImportResult(section_id, dest))
    if not results:
        raise FileNotFoundError(
            f"No importable files (.md/.txt{'/.pdf' if include_pdf else ''}) under {src}"
        )
    return results
