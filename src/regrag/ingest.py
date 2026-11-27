"""Chunk Documents into retrievable passages.

Chunking is paragraph-aware: we pack whole paragraphs up to `chunk_size`, then
start a new chunk, carrying `chunk_overlap` characters of tail context so a fact
that straddles a boundary is still retrievable from both sides. Each chunk keeps
a back-pointer to its source section so retrieval results can be cited and
scored against the gold section ids.
"""

from __future__ import annotations

from dataclasses import dataclass

from regrag.corpus import Document


@dataclass(frozen=True)
class Chunk:
    chunk_id: str          # e.g. "COBS 9A.2#2"
    section_id: str
    title: str
    status: str
    source_url: str
    superseded_by: str
    text: str

    @property
    def is_current(self) -> bool:
        return self.status == "in_force"


def _split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def chunk_document(doc: Document, chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    paras = _split_paragraphs(doc.text)
    chunks: list[str] = []
    buf = ""
    for para in paras:
        if buf and len(buf) + len(para) + 2 > chunk_size:
            chunks.append(buf)
            # Carry the tail of the previous chunk as overlap.
            tail = buf[-chunk_overlap:] if chunk_overlap else ""
            buf = (tail + "\n\n" + para).strip() if tail else para
        else:
            buf = (buf + "\n\n" + para).strip() if buf else para
    if buf:
        chunks.append(buf)

    return [
        Chunk(
            chunk_id=f"{doc.section_id}#{i}",
            section_id=doc.section_id,
            title=doc.title,
            status=doc.status,
            source_url=doc.source_url,
            superseded_by=doc.superseded_by,
            text=text,
        )
        for i, text in enumerate(chunks)
    ]


def chunk_documents(
    docs: list[Document], chunk_size: int, chunk_overlap: int
) -> list[Chunk]:
    out: list[Chunk] = []
    for doc in docs:
        out.extend(chunk_document(doc, chunk_size, chunk_overlap))
    return out
