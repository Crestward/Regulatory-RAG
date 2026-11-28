"""Central configuration, resolved from environment variables with sane defaults.

Everything the pipeline needs to be reproducible lives here so that evals,
the CLI, and tests all share one source of truth.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Project root = two levels up from this file (src/regrag/config.py). Used for
# dev-time working dirs (e.g. the on-disk index). In a non-editable install this
# points into site-packages, which is why the *corpus* default below is anchored
# to the package dir instead.
ROOT = Path(__file__).resolve().parents[2]

# The package directory itself (src/regrag, or site-packages/regrag once
# installed). The example corpus ships inside the package (see pyproject
# package-data), so anchoring the default here makes `pip install regrag` work
# out of the box in both editable and non-editable installs.
_PKG_DIR = Path(__file__).resolve().parent

_DOTENV_LOADED = False


def load_dotenv(*, override: bool = False) -> None:
    """Load KEY=VALUE lines from a `.env` file (cwd first, then project root)
    into the environment, without overriding already-set vars. Dependency-free;
    runs once. Lets clone-and-run users keep settings in one file."""
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    _DOTENV_LOADED = True
    for env_path in (Path.cwd() / ".env", ROOT / ".env"):
        if not env_path.is_file():
            continue
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip().strip('"').strip("'")
            if key and (override or key not in os.environ):
                os.environ[key] = value


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        return default


@dataclass(frozen=True)
class Config:
    """Immutable run configuration.

    Construct with `Config.from_env()` so environment overrides are applied
    consistently; pass explicit kwargs in tests for determinism.
    """

    # Corpus + index locations. The corpus default is package-relative (ships as
    # package data); the index is a dev-time working dir under the repo root.
    corpus_dir: Path = _PKG_DIR / "data" / "fsma2000"
    index_dir: Path = ROOT / "index"

    # Chunking. 500/100 won the Phase 5 ablation (best MRR at equal recall);
    # see scripts/ablate_retrieval.py.
    chunk_size: int = 500          # target characters per chunk
    chunk_overlap: int = 100       # characters of overlap between chunks

    # Retrieval.
    embedder: str = "tfidf"        # dense backend: tfidf | local | voyage | openai
    embed_base_url: str = ""       # OpenAI-compatible embeddings endpoint (…/v1)
    embed_model: str = ""          # embeddings model name (for openai backend)
    retriever: str = "hybrid"      # dense | bm25 | hybrid
    rerank: bool = False           # reorder candidates with an LLM reranker
    rerank_fetch_k: int = 20       # candidates to fetch before reranking
    top_k: int = 5

    # Generation (LLM provider). provider: auto | anthropic | openai | extractive.
    # "auto": base_url set -> openai-compatible; else ANTHROPIC_API_KEY -> anthropic;
    # else the offline extractive fallback.
    llm_provider: str = "auto"
    llm_base_url: str = ""          # OpenAI-compatible chat endpoint (…/v1)
    model: str = "claude-sonnet-5-5"  # LLM model name (any provider)
    temperature: float = 0.0
    max_tokens: int = 1024

    @classmethod
    def from_env(cls) -> "Config":
        load_dotenv()  # pick up a .env file if present (no-op after first call)

        def _str(name: str, default: str) -> str:
            # Treat an empty/whitespace env var as unset, so `REGRAG_RETRIEVER=`
            # (e.g. a mapping-form compose entry) falls back to the default rather
            # than silently clobbering it with "".
            val = os.environ.get(name)
            return val if val and val.strip() else default

        corpus = _str("REGRAG_CORPUS_DIR", "")
        # Model name: explicit REGRAG_LLM_MODEL wins, then ANTHROPIC_MODEL, then default.
        model = _str("REGRAG_LLM_MODEL", "") or _str("ANTHROPIC_MODEL", cls.model)
        return cls(
            corpus_dir=Path(corpus) if corpus else cls.corpus_dir,
            chunk_size=_env_int("REGRAG_CHUNK_SIZE", cls.chunk_size),
            chunk_overlap=_env_int("REGRAG_CHUNK_OVERLAP", cls.chunk_overlap),
            embedder=_str("REGRAG_EMBEDDER", cls.embedder),
            embed_base_url=_str("REGRAG_EMBED_BASE_URL", cls.embed_base_url),
            embed_model=_str("REGRAG_EMBED_MODEL", cls.embed_model),
            retriever=_str("REGRAG_RETRIEVER", cls.retriever),
            rerank=os.environ.get("REGRAG_RERANK", "").lower() in {"1", "true", "yes"},
            rerank_fetch_k=_env_int("REGRAG_RERANK_FETCH_K", cls.rerank_fetch_k),
            top_k=_env_int("REGRAG_TOP_K", cls.top_k),
            llm_provider=_str("REGRAG_LLM_PROVIDER", cls.llm_provider),
            llm_base_url=_str("REGRAG_LLM_BASE_URL", cls.llm_base_url),
            model=model,
            temperature=_env_float("REGRAG_LLM_TEMPERATURE", cls.temperature),
            max_tokens=_env_int("REGRAG_MAX_TOKENS", cls.max_tokens),
        )

    def resolved_provider(self) -> str:
        """Resolve 'auto' to a concrete provider from the environment/config."""
        if self.llm_provider != "auto":
            return self.llm_provider
        if self.llm_base_url:
            return "openai"
        if os.environ.get("ANTHROPIC_API_KEY"):
            return "anthropic"
        return "extractive"

    @property
    def has_api_key(self) -> bool:
        return bool(os.environ.get("ANTHROPIC_API_KEY"))
