"""The end-to-end RAG pipeline: corpus -> chunks -> store -> retrieve -> generate.

`load_pipeline()` is the one call most code needs. It builds an in-memory index
from the corpus (cheap at this size) or loads a prebuilt one from disk.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from regrag.config import Config
from regrag.corpus import load_documents
from regrag.generate import Generation, build_generator
from regrag.ingest import chunk_documents
from regrag.retrieve import Retrieved, Retriever
from regrag.store import VectorStore

_CITE_RE = re.compile(r"\[([A-Z]{3,5}\s?[0-9][0-9A-Z.]*)\]")


@dataclass(frozen=True)
class Answer:
    question: str
    text: str
    retrieved: list[Retrieved]
    backend: str
    citations: list[str] = field(default_factory=list)

    @property
    def retrieved_section_ids(self) -> list[str]:
        # De-duplicated, retrieval order preserved.
        seen: dict[str, None] = {}
        for r in self.retrieved:
            seen.setdefault(r.chunk.section_id, None)
        return list(seen)


class RagPipeline:
    def __init__(self, config: Config, store: VectorStore) -> None:
        self.config = config
        self.store = store
        self.retriever = Retriever(store, config.top_k)
        self.generator = build_generator(config.model, config.max_tokens)

    def retrieve(self, question: str, top_k: int | None = None) -> list[Retrieved]:
        return self.retriever.retrieve(question, top_k)

    def answer(self, question: str, top_k: int | None = None) -> Answer:
        retrieved = self.retrieve(question, top_k)
        gen: Generation = self.generator.generate(question, retrieved)
        citations = _CITE_RE.findall(gen.text)
        # Normalise whitespace in citations (e.g. "PRIN2.1" -> "PRIN 2.1").
        citations = [_normalise_cite(c) for c in citations]
        return Answer(
            question=question,
            text=gen.text,
            retrieved=retrieved,
            backend=gen.backend,
            citations=list(dict.fromkeys(citations)),  # dedupe, keep order
        )


def _normalise_cite(cite: str) -> str:
    m = re.match(r"([A-Z]{3,5})\s?(.*)", cite)
    return f"{m.group(1)} {m.group(2)}".strip() if m else cite


def load_pipeline(config: Config | None = None, *, use_disk: bool = False) -> RagPipeline:
    """Build (or load) the index and return a ready pipeline.

    use_disk=True loads a prebuilt index from `config.index_dir` (run
    `scripts/build_index.py` first). The default rebuilds in memory, which is
    fast for this corpus and keeps evals hermetic.
    """
    config = config or Config.from_env()
    if use_disk and VectorStore.exists(config.index_dir):
        store = VectorStore.load(config.index_dir)
    else:
        from regrag.embeddings import build_embedder

        docs = load_documents(config.corpus_dir)
        chunks = chunk_documents(docs, config.chunk_size, config.chunk_overlap)
        store = VectorStore.build(chunks, build_embedder(config.embedder))
    return RagPipeline(config, store)
