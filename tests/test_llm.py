"""Tests for the BYO LLM provider layer (offline, via a local mock server)."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from regrag.config import Config
from regrag.generate import ExtractiveGenerator, LLMGenerator, build_generator
from regrag.llm import OpenAICompatibleProvider, ProviderError, build_provider


# --- provider resolution ------------------------------------------------

def test_auto_resolves_to_openai_when_base_url_set(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    cfg = Config(llm_provider="auto", llm_base_url="http://localhost:11434/v1")
    assert cfg.resolved_provider() == "openai"


def test_auto_resolves_to_anthropic_when_key_set(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    cfg = Config(llm_provider="auto")
    assert cfg.resolved_provider() == "anthropic"


def test_auto_resolves_to_extractive_when_nothing_set(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    cfg = Config(llm_provider="auto")
    assert cfg.resolved_provider() == "extractive"
    assert build_provider(cfg) is None


def test_build_generator_falls_back_to_extractive(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    gen = build_generator(Config(llm_provider="auto"))
    assert isinstance(gen, ExtractiveGenerator)


def test_openai_provider_requires_base_url_and_model():
    with pytest.raises(ProviderError):
        OpenAICompatibleProvider("", "m", None)
    with pytest.raises(ProviderError):
        OpenAICompatibleProvider("http://x/v1", "", None)


# --- OpenAI-compatible completion via a mock server ---------------------

class _ChatHandler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        self.rfile.read(n)
        payload = json.dumps(
            {"choices": [{"message": {"role": "assistant", "content": "ok [FSMA 2000 s.19]"}}]}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture()
def mock_server():
    srv = HTTPServer(("127.0.0.1", 0), _ChatHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1"
    srv.shutdown()


def test_openai_compatible_complete(mock_server):
    provider = OpenAICompatibleProvider(mock_server, "mock", None)
    assert provider.name == "openai:mock"
    out = provider.complete("sys", "user", max_tokens=64, temperature=0.0)
    assert out == "ok [FSMA 2000 s.19]"


def test_openai_provider_clear_error_on_bad_host():
    provider = OpenAICompatibleProvider("http://127.0.0.1:1/v1", "mock", None)
    with pytest.raises(ProviderError):
        provider.complete("sys", "user", 16, 0.0)
