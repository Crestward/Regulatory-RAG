"""A local, zero-dependency web dashboard for regrag.

The no-code entry point: run `regrag serve`, open the browser, and drive the
whole pipeline from a form — switch the LLM, the embedder, the retriever, the
reranker, chunking and top_k, point at another corpus, and ask questions — all
without touching a `.env` file or the command line. (Env vars remain the path
for scripting and more technical users; the dashboard writes nothing to disk.)

Built on the standard library's `http.server` on purpose: no FastAPI/uvicorn to
install, so the default entry point works the moment the repo is cloned. Bound
to localhost only; it is a single-user tool for your own machine.

Design notes:
- The expensive step (embedding the corpus into a vector store) is cached by the
  settings that actually affect it, so changing only the LLM or top_k is instant
  while changing the embedder/chunking/corpus transparently rebuilds the index.
- Every request is self-contained: the posted settings build a `Config` for that
  one answer. Nothing is mutated globally, so two browser tabs can hold different
  setups at once.
"""

from __future__ import annotations

import dataclasses
import json
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from regrag import __version__
from regrag.config import Config
from regrag.corpus import load_documents
from regrag.ingest import chunk_documents
from regrag.pipeline import RagPipeline, embedder_for
from regrag.store import VectorStore

_WEB_DIR = Path(__file__).resolve().parent / "web"

# Allowed option values, surfaced to the UI as dropdowns and validated here so a
# crafted request can't push an unsupported backend into the config.
EMBEDDERS = ["tfidf", "local", "voyage", "openai"]
RETRIEVERS = ["dense", "bm25", "hybrid"]
PROVIDERS = ["auto", "extractive", "openai", "anthropic"]

# Cache built vector stores by the settings that affect indexing. Switching only
# the LLM (or top_k / rerank) reuses the store; switching the corpus, chunking or
# embedder rebuilds it once and then caches that too.
_store_cache: dict[tuple, VectorStore] = {}


def _clamp(value, lo, hi, default):
    try:
        v = int(value)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, v))


def _config_from_settings(settings: dict) -> Config:
    """Build a one-off Config from posted UI settings, layered over the ambient
    environment (so API keys in the shell/.env still apply). Unknown or malformed
    values fall back to the defaults rather than erroring."""
    base = Config.from_env()
    s = settings or {}

    embedder = s.get("embedder", base.embedder)
    if embedder not in EMBEDDERS:
        embedder = base.embedder
    retriever = s.get("retriever", base.retriever)
    if retriever not in RETRIEVERS:
        retriever = base.retriever
    provider = s.get("llm_provider", base.llm_provider)
    if provider not in PROVIDERS:
        provider = base.llm_provider

    corpus_raw = (s.get("corpus_dir") or "").strip()
    corpus_dir = Path(corpus_raw) if corpus_raw else base.corpus_dir

    try:
        temperature = float(s.get("temperature", base.temperature))
    except (TypeError, ValueError):
        temperature = base.temperature

    return dataclasses.replace(
        base,
        corpus_dir=corpus_dir,
        chunk_size=_clamp(s.get("chunk_size"), 100, 4000, base.chunk_size),
        chunk_overlap=_clamp(s.get("chunk_overlap"), 0, 1000, base.chunk_overlap),
        embedder=embedder,
        embed_base_url=(s.get("embed_base_url") or base.embed_base_url).strip(),
        embed_model=(s.get("embed_model") or base.embed_model).strip(),
        retriever=retriever,
        rerank=bool(s.get("rerank", base.rerank)),
        top_k=_clamp(s.get("top_k"), 1, 20, base.top_k),
        llm_provider=provider,
        llm_base_url=(s.get("llm_base_url") or base.llm_base_url).strip(),
        model=(s.get("model") or base.model).strip() or base.model,
        temperature=max(0.0, min(2.0, temperature)),
        max_tokens=_clamp(s.get("max_tokens"), 16, 8192, base.max_tokens),
    )


def _store_for(config: Config) -> VectorStore:
    key = (
        str(config.corpus_dir),
        config.chunk_size,
        config.chunk_overlap,
        config.embedder,
        config.embed_base_url,
        config.embed_model,
    )
    store = _store_cache.get(key)
    if store is None:
        docs = load_documents(config.corpus_dir)
        chunks = chunk_documents(docs, config.chunk_size, config.chunk_overlap)
        store = VectorStore.build(chunks, embedder_for(config))
        _store_cache[key] = store
    return store


def _corpus_stats(store: VectorStore) -> dict:
    return {
        "sections": len({c.section_id for c in store.chunks}),
        "chunks": len(store.chunks),
    }


def answer_payload(question: str, settings: dict) -> dict:
    """Run one question through a pipeline built from `settings` and return a
    JSON-serialisable result (answer, backend, citations, retrieved passages)."""
    config = _config_from_settings(settings)
    store = _store_for(config)
    pipeline = RagPipeline(config, store)
    ans = pipeline.answer(question)
    return {
        "question": ans.question,
        "answer": ans.text,
        "backend": ans.backend,
        "citations": ans.citations,
        "resolved_provider": config.resolved_provider(),
        "model": config.model,
        "corpus": _corpus_stats(store),
        "retrieved": [
            {
                "rank": r.rank + 1,
                "section_id": r.chunk.section_id,
                "title": r.chunk.title,
                "score": round(float(r.score), 4),
                "is_current": r.chunk.is_current,
                "superseded_by": r.chunk.superseded_by or "",
                "snippet": r.chunk.text[:360].strip(),
            }
            for r in ans.retrieved
        ],
    }


def options_payload() -> dict:
    """Defaults + the allowed option sets, so the UI can render the form and
    pre-fill it from the current environment/.env."""
    base = Config.from_env()
    return {
        "version": __version__,
        "defaults": {
            "chunk_size": base.chunk_size,
            "chunk_overlap": base.chunk_overlap,
            "embedder": base.embedder,
            "embed_base_url": base.embed_base_url,
            "embed_model": base.embed_model,
            "retriever": base.retriever,
            "rerank": base.rerank,
            "top_k": base.top_k,
            "llm_provider": base.llm_provider,
            "llm_base_url": base.llm_base_url,
            "model": base.model,
            "temperature": base.temperature,
            "max_tokens": base.max_tokens,
            "corpus_dir": str(base.corpus_dir),
        },
        "options": {
            "embedder": EMBEDDERS,
            "retriever": RETRIEVERS,
            "llm_provider": PROVIDERS,
        },
        "resolved_provider": base.resolved_provider(),
    }


class _Handler(BaseHTTPRequestHandler):
    server_version = f"regrag/{__version__}"

    def log_message(self, *args) -> None:  # keep the console quiet
        pass

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, name: str, content_type: str) -> None:
        path = _WEB_DIR / name
        try:
            body = path.read_bytes()
        except OSError:
            self.send_error(404, "not found")
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._send_file("index.html", "text/html; charset=utf-8")
        elif self.path == "/api/options":
            self._send_json(options_payload())
        else:
            self.send_error(404, "not found")

    def do_POST(self) -> None:
        if self.path != "/api/ask":
            self.send_error(404, "not found")
            return
        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length else b"{}"
            data = json.loads(raw.decode("utf-8") or "{}")
            question = (data.get("question") or "").strip()
            if not question:
                self._send_json({"error": "Please enter a question."}, status=400)
                return
            self._send_json(answer_payload(question, data.get("settings") or {}))
        except Exception as exc:  # surface a readable error to the UI
            traceback.print_exc()
            self._send_json({"error": f"{type(exc).__name__}: {exc}"}, status=500)


def serve(host: str = "127.0.0.1", port: int = 8000) -> int:
    httpd = ThreadingHTTPServer((host, port), _Handler)
    url = f"http://{host}:{port}"
    print(f"regrag dashboard running at {url}  (Ctrl-C to stop)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        httpd.server_close()
    return 0
