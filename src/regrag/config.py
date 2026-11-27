"""Central configuration, resolved from environment variables with sane defaults.

Everything the pipeline needs to be reproducible lives here so that evals,
the CLI, and tests all share one source of truth.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Project root = two levels up from this file (src/regrag/config.py).
ROOT = Path(__file__).resolve().parents[2]


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Config:
    """Immutable run configuration.

    Construct with `Config.from_env()` so environment overrides are applied
    consistently; pass explicit kwargs in tests for determinism.
    """

    # Corpus + index locations.
    corpus_dir: Path = ROOT / "data" / "fsma2000"
    index_dir: Path = ROOT / "index"

    # Chunking.
    chunk_size: int = 900          # target characters per chunk
    chunk_overlap: int = 150       # characters of overlap between chunks

    # Retrieval.
    embedder: str = "tfidf"        # tfidf | local | voyage
    top_k: int = 5

    # Generation.
    model: str = "claude-opus-5-5"
    max_tokens: int = 1024

    @classmethod
    def from_env(cls) -> "Config":
        corpus = os.environ.get("REGRAG_CORPUS_DIR")
        return cls(
            corpus_dir=Path(corpus) if corpus else cls.corpus_dir,
            embedder=os.environ.get("REGRAG_EMBEDDER", cls.embedder),
            top_k=_env_int("REGRAG_TOP_K", cls.top_k),
            model=os.environ.get("ANTHROPIC_MODEL", cls.model),
        )

    @property
    def has_api_key(self) -> bool:
        return bool(os.environ.get("ANTHROPIC_API_KEY"))
