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
from regrag.retrieve import Retrieved, build_retriever
from regrag.store import VectorStore

# A citation is any bracketed token that contains a digit (legal section refs
# always do). We then canonicalise it against known section ids, so a cite that
# matches nothing retrieved is correctly counted as ungrounded (hallucinated).
_CITE_RE = re.compile(r"\[([^\]\n]{1,60})\]")


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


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
        self.retriever = build_retriever(config, store)
        self.generator = build_generator(config)

    def retrieve(self, question: str, top_k: int | None = None) -> list[Retrieved]:
        return self.retriever.retrieve(question, top_k)

    def answer(self, question: str, top_k: int | None = None) -> Answer:
        retrieved = self.retrieve(question, top_k)
        gen: Generation = self.generator.generate(question, retrieved)
        known_ids = [c.section_id for c in self.store.chunks]
        citations = _extract_citations(gen.text, known_ids)
        return Answer(
            question=question,
            text=gen.text,
            retrieved=retrieved,
            backend=gen.backend,
            citations=citations,
        )


def _extract_citations(text: str, known_ids: list[str]) -> list[str]:
    """Pull bracketed citation tokens from the answer and map each to a canonical
    known section id (normalised exact match). A token counts as a citation if it
    matches a known id (works for any id format, digits or not) OR it is
    digit-bearing (catches hallucinated refs like `[FSMA 2000 s.99]` that match no
    known id). Non-matching tokens are kept verbatim so they lower groundedness."""
    canon = {_norm(k): k for k in known_ids}
    out: list[str] = []
    for tok in _CITE_RE.findall(text):
        tok = tok.strip()
        nt = _norm(tok)
        if nt in canon:
            out.append(canon[nt])
        elif any(ch.isdigit() for ch in tok):
            out.append(tok)
    return list(dict.fromkeys(out))  # dedupe, keep order


def embedder_for(config: Config):
    """Construct the configured embedding backend, threading the OpenAI-compatible
    endpoint settings and (env-sourced) key through for the `openai` backend."""
    import os

    from regrag.embeddings import build_embedder

    key = os.environ.get("REGRAG_EMBED_API_KEY") or os.environ.get("OPENAI_API_KEY")
    return build_embedder(
        config.embedder,
        base_url=config.embed_base_url,
        model=config.embed_model,
        api_key=key,
    )


def load_pipeline(config: Config | None = None, *, use_disk: bool = False) -> RagPipeline:
    """Build (or load) the index and return a ready pipeline.

    use_disk=True loads a prebuilt index from `config.index_dir` (run
    `scripts/build_index.py` first). The default rebuilds in memory, which is
    fast for this corpus and keeps evals hermetic.
    """
    config = config or Config.from_env()
    if use_disk and VectorStore.exists(config.index_dir):
        store = VectorStore.load(config.index_dir, embedder=embedder_for(config))
    else:
        docs = load_documents(config.corpus_dir)
        chunks = chunk_documents(docs, config.chunk_size, config.chunk_overlap)
        store = VectorStore.build(chunks, embedder_for(config))
    return RagPipeline(config, store)
