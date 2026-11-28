"""Pluggable embedding backends.

The default `tfidf` backend is pure numpy: it needs no API key and no model
download, so the whole pipeline and the eval harness run offline out of the box.
`local` (sentence-transformers) and `voyage` (Voyage AI) are dense alternatives
you can opt into; they are imported lazily so the hard dependency stays optional.

Every backend implements the same contract:

    fit(corpus: list[str]) -> None     # learn vocabulary/idf; no-op for dense
    encode(texts: list[str]) -> np.ndarray  # (n, dim), L2-normalised rows

L2-normalised rows mean a dot product is cosine similarity, which keeps the
store's search a single matrix multiply regardless of backend.
"""

from __future__ import annotations

import math
import re
from typing import Protocol

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _l2_normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


class Embedder(Protocol):
    name: str
    dim: int

    def fit(self, corpus: list[str]) -> None: ...
    def encode(self, texts: list[str]) -> np.ndarray: ...


class TfidfEmbedder:
    """Hand-rolled TF-IDF with sublinear term frequency and smoothed idf.

    Lexical retrieval is a strong, transparent baseline for regulatory text,
    where the right answer usually shares exact terminology ("client money",
    "suitability") with the query. Keeping it in-repo (rather than reaching for
    scikit-learn) makes the retrieval math auditable, which is the point of the
    eval suite.
    """

    name = "tfidf"

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {}
        self.idf: np.ndarray | None = None
        self.dim = 0

    def fit(self, corpus: list[str]) -> None:
        vocab: dict[str, int] = {}
        doc_freq: dict[int, int] = {}
        for text in corpus:
            seen: set[int] = set()
            for tok in tokenize(text):
                idx = vocab.setdefault(tok, len(vocab))
                if idx not in seen:
                    seen.add(idx)
                    doc_freq[idx] = doc_freq.get(idx, 0) + 1
        n_docs = max(len(corpus), 1)
        idf = np.zeros(len(vocab), dtype=np.float32)
        for idx in range(len(vocab)):
            df = doc_freq.get(idx, 0)
            # Smoothed idf; +1 keeps terms in every doc from vanishing.
            idf[idx] = math.log((1 + n_docs) / (1 + df)) + 1.0
        self.vocab = vocab
        self.idf = idf
        self.dim = len(vocab)

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.idf is None:
            raise RuntimeError("TfidfEmbedder.encode called before fit().")
        rows = np.zeros((len(texts), self.dim), dtype=np.float32)
        for r, text in enumerate(texts):
            counts: dict[int, int] = {}
            for tok in tokenize(text):
                idx = self.vocab.get(tok)
                if idx is not None:
                    counts[idx] = counts.get(idx, 0) + 1
            for idx, cnt in counts.items():
                # Sublinear tf dampens the effect of very frequent terms.
                rows[r, idx] = (1.0 + math.log(cnt)) * self.idf[idx]
        return _l2_normalise(rows)


class SentenceTransformerEmbedder:
    """Dense local embeddings via sentence-transformers (optional dependency)."""

    name = "local"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - optional path
            raise ImportError(
                "REGRAG_EMBEDDER=local needs sentence-transformers: "
                "pip install 'regrag[local-embeddings]'"
            ) from exc
        self._model = SentenceTransformer(model_name)
        # API renamed across versions; prefer the new name, fall back to the old.
        get_dim = getattr(self._model, "get_embedding_dimension", None) or \
            self._model.get_sentence_embedding_dimension
        self.dim = get_dim()

    def fit(self, corpus: list[str]) -> None:
        # Pretrained; nothing to learn.
        return None

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return _l2_normalise(np.asarray(vecs, dtype=np.float32))


class VoyageEmbedder:
    """Dense embeddings via Voyage AI (optional dependency, API key required)."""

    name = "voyage"

    def __init__(self, model_name: str = "voyage-3") -> None:
        try:
            import voyageai
        except ImportError as exc:  # pragma: no cover - optional path
            raise ImportError(
                "REGRAG_EMBEDDER=voyage needs voyageai: pip install 'regrag[voyage]'"
            ) from exc
        self._client = voyageai.Client()
        self._model_name = model_name
        self.dim = 1024  # voyage-3

    def fit(self, corpus: list[str]) -> None:
        return None

    def encode(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - network
        result = self._client.embed(texts, model=self._model_name, input_type="document")
        return _l2_normalise(np.asarray(result.embeddings, dtype=np.float32))


class OpenAICompatibleEmbedder:
    """Dense embeddings via any OpenAI-compatible `/v1/embeddings` endpoint.

    Covers OpenAI and local runtimes that expose the same API (Ollama, LM Studio,
    vLLM) — the embeddings counterpart of the BYO LLM provider. Raw HTTP, no extra
    dependency. Base URL / model / key come from config; the key is optional for
    local servers."""

    name = "openai"

    def __init__(self, base_url: str, model: str, api_key: str | None):
        if not base_url or not model:
            raise ValueError(
                "openai embeddings need REGRAG_EMBED_BASE_URL and REGRAG_EMBED_MODEL "
                "(e.g. http://localhost:11434/v1 and nomic-embed-text)."
            )
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key
        self.dim = 0  # set after first encode

    def fit(self, corpus: list[str]) -> None:
        return None

    def encode(self, texts: list[str]) -> np.ndarray:  # pragma: no cover - network
        import json
        import urllib.request

        url = f"{self._base_url}/embeddings"
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        payload = {"model": self._model, "input": texts}
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.load(resp)
        vecs = [row["embedding"] for row in data["data"]]
        arr = np.asarray(vecs, dtype=np.float32)
        self.dim = arr.shape[1]
        return _l2_normalise(arr)


def build_embedder(name: str, *, base_url: str = "", model: str = "", api_key: str | None = None) -> Embedder:
    if name == "tfidf":
        return TfidfEmbedder()
    if name == "local":
        return SentenceTransformerEmbedder()
    if name == "voyage":
        return VoyageEmbedder()
    if name == "openai":
        return OpenAICompatibleEmbedder(base_url, model, api_key)
    raise ValueError(f"Unknown embedder {name!r}; expected tfidf | local | voyage | openai.")
