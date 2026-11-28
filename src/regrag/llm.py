"""Bring-your-own LLM providers.

One interface, three ways to get a completion:

- `OpenAICompatibleProvider` — raw HTTP to any `/v1/chat/completions` endpoint.
  Covers OpenAI, Ollama, LM Studio, vLLM, OpenRouter, Together — i.e. most local
  runtimes and cloud gateways — with no extra dependency.
- `AnthropicProvider` — the native Anthropic SDK.
- (no provider) — the caller falls back to the offline extractive answerer.

Secrets are read from the environment inside the provider, never stored in
`Config`. `build_provider()` turns a resolved `Config` into a provider instance
(or None, meaning "use the extractive fallback").
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Protocol


class LLMProvider(Protocol):
    name: str

    def complete(self, system: str, user: str, max_tokens: int, temperature: float) -> str:
        ...


class ProviderError(RuntimeError):
    """Raised with a clear, user-facing message when a provider call fails."""


# --- OpenAI-compatible (local runtimes + most cloud gateways) ------------

class OpenAICompatibleProvider:
    def __init__(self, base_url: str, model: str, api_key: str | None):
        if not base_url:
            raise ProviderError(
                "OpenAI-compatible provider needs a base URL "
                "(set REGRAG_LLM_BASE_URL, e.g. http://localhost:11434/v1 for Ollama)."
            )
        if not model:
            raise ProviderError(
                "OpenAI-compatible provider needs a model name "
                "(set REGRAG_LLM_MODEL, e.g. llama3.1 or gpt-4o-mini)."
            )
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.name = f"openai:{model}"

    def complete(self, system: str, user: str, max_tokens: int, temperature: float) -> str:
        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                data = json.load(resp)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")[:300]
            raise ProviderError(
                f"LLM endpoint {url} returned HTTP {exc.code}. "
                f"Check the model is available and the key is valid. Body: {body}"
            ) from exc
        except urllib.error.URLError as exc:
            raise ProviderError(
                f"Could not reach LLM endpoint {url} ({exc.reason}). "
                "Is the local server running (e.g. `ollama serve`)?"
            ) from exc
        try:
            return data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"Unexpected response shape from {url}: {data!r}") from exc


# --- Anthropic (native SDK) ---------------------------------------------

class AnthropicProvider:
    def __init__(self, model: str, api_key: str | None = None):
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - optional dep
            raise ProviderError(
                "The anthropic provider needs the SDK: pip install anthropic"
            ) from exc
        if not (api_key or os.environ.get("ANTHROPIC_API_KEY")):
            raise ProviderError(
                "The anthropic provider needs ANTHROPIC_API_KEY (or `ant auth login`)."
            )
        self._client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        self.model = model
        self.name = f"anthropic:{model}"

    def complete(self, system: str, user: str, max_tokens: int, temperature: float) -> str:
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in resp.content if b.type == "text").strip()


# --- Local Hugging Face model (no server, no key) -----------------------

class TransformersProvider:
    """Run a local Hugging Face instruct model via `transformers` — no server or
    API key needed. Heavier than an OpenAI-compatible call, but lets a fully
    offline machine still bring a real LLM (e.g. HuggingFaceTB/SmolLM2-360M-Instruct)."""

    _CACHE: dict = {}

    def __init__(self, model: str):
        try:
            from transformers import pipeline
        except ImportError as exc:  # pragma: no cover - optional dep
            raise ProviderError(
                "The transformers provider needs: pip install 'regrag[local-llm]'"
            ) from exc
        if model not in self._CACHE:
            self._CACHE[model] = pipeline("text-generation", model=model, device=-1)
        self._pipe = self._CACHE[model]
        self.model = model
        self.name = f"transformers:{model}"

    def complete(self, system: str, user: str, max_tokens: int, temperature: float) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        out = self._pipe(
            messages,
            max_new_tokens=max_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            return_full_text=False,
        )
        gen = out[0]["generated_text"]
        # transformers returns either a string or the chat list depending on version.
        if isinstance(gen, list):
            return gen[-1]["content"].strip()
        return str(gen).strip()


# --- factory ------------------------------------------------------------

def build_provider(config) -> LLMProvider | None:
    """Return a provider for `config`, or None to use the extractive fallback.

    Raises ProviderError only when a provider is explicitly requested but
    misconfigured; in 'auto' mode a missing/unknown setup returns None.
    """
    provider = config.resolved_provider()
    if provider in ("extractive", "none", ""):
        return None
    if provider == "openai":
        key = os.environ.get("REGRAG_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        return OpenAICompatibleProvider(config.llm_base_url, config.model, key)
    if provider == "anthropic":
        return AnthropicProvider(config.model)
    if provider == "transformers":
        return TransformersProvider(config.model)
    raise ProviderError(
        f"Unknown LLM provider {provider!r}; expected auto|anthropic|openai|transformers|extractive."
    )
