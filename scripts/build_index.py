"""Build and persist the vector index to `index/` for use with `regrag --disk`.

    python scripts/build_index.py

The default workflow rebuilds in memory (fast at this corpus size), so this is
optional — it exists to exercise the persistence path and to stand in for the
deployed service's build step.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from regrag.config import Config
from regrag.corpus import load_documents
from regrag.embeddings import build_embedder
from regrag.ingest import chunk_documents
from regrag.store import VectorStore


def main() -> int:
    config = Config.from_env()
    docs = load_documents(config.corpus_dir)
    chunks = chunk_documents(docs, config.chunk_size, config.chunk_overlap)
    store = VectorStore.build(chunks, build_embedder(config.embedder))
    store.save(config.index_dir)
    print(f"Indexed {len(docs)} sections -> {len(chunks)} chunks "
          f"({config.embedder}) into {config.index_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
