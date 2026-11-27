# Phase 2 — Bring-your-own-model provider layer

> What this phase did: made the "brain" of the system **swappable**. You can now
> plug in a model running on your own laptop, a model from a cloud company, or no
> model at all — and the rest of the firm doesn't notice the difference. Same for
> the part that decides which pages are relevant.

---

## Part 1 — In plain terms (the law firm analogy)

Until now our firm had a specific hiring arrangement: the expensive expert
paralegal was always a particular person (Claude), and if they weren't available,
the plain stand-in took over. That's limiting. What if you'd rather hire a
paralegal who works entirely inside your own office and never phones anything out
(a local model on your computer)? Or a different outside expert (a cloud model
from another company)? Our firm's vision is **"bring your own paralegal."**

### A standard job description

The trick is to stop caring *who* the paralegal is and only care that they can do
one well-defined job: "Here's the question and here are the pages — write a cited
answer." We wrote that as a **standard job description** (a shared interface). Any
paralegal who can follow it can be hired, no matter where they come from.

Three kinds of hire now fit the same description:

1. **Someone in your own building** — a model running locally (via Ollama, LM
   Studio, and similar). Nothing leaves your computer; no key, no bill, works
   with the internet off. Great for privacy.
2. **An outside agency** — any service that speaks the common industry format
   (the "OpenAI-compatible" way of talking). This one adapter covers a *huge*
   range of providers at once, because they all agreed to speak the same way.
3. **The original expert** — Claude, through its own native channel.

And if you hire nobody, the **plain stand-in** (the extractive answerer) still
does the job, so the firm never stops working.

### You tell the firm who to hire — once

You don't rewire anything to switch paralegals. You set one instruction in a
config file — "use the person at this address" — and the firm figures out the
rest. If you give it a local address, it hires locally. If you give it a cloud
key, it hires the cloud. If you give it nothing, the stand-in steps in. The firm
even **tells you who it hired** when it starts up.

### The same idea for the clerk

We applied the identical trick to the **clerk** (the part that finds relevant
pages). The clerk can now also "bring their own" way of judging relevance — the
simple word-matching we already had, or a smarter method powered by a local or
cloud model. Same standard-job-description idea.

### Graceful under failure

Real hires flake: the local model isn't running, the key is wrong, the address is
a typo. Instead of the whole firm grinding to a halt, a failed hire **falls back
to the stand-in** and tells you plainly what went wrong ("couldn't reach the model
at that address — is the local server running?"). The work gets done; you get a
clear message.

**Where Phase 2 leaves us:** the brain and the relevance-finder are both
swappable. The firm is genuinely "bring your own model" — local, cloud, or
nothing — chosen by one setting, with honest messages when a choice doesn't work.

---

## Part 2 — In technical terms

### The provider interface (`regrag/llm.py`)

A tiny `Protocol`:

```python
class LLMProvider(Protocol):
    name: str
    def complete(self, system: str, user: str, max_tokens: int, temperature: float) -> str: ...
```

Three implementations, all behind it:

- **`OpenAICompatibleProvider`** — raw HTTP `POST {base_url}/chat/completions`
  with the standard `{model, messages, max_tokens, temperature}` body, parsing
  `choices[0].message.content`. **No SDK dependency** — just `urllib`/`json` — so
  it stays dependency-light and portable. This single adapter covers OpenAI,
  Ollama, LM Studio, vLLM, OpenRouter, Together, etc., because they all expose the
  `/v1/chat/completions` shape. The API key is optional (local servers don't need
  one) and read from the environment, never stored in config.
- **`AnthropicProvider`** — the native `anthropic` SDK (`messages.create`),
  imported lazily so the dependency stays optional.
- **Errors** are normalised to `ProviderError` with actionable messages (bad
  host, HTTP status + body snippet, unexpected response shape).

### Selection & the shared prompt

- **`Config.resolved_provider()`** turns `auto` into a concrete choice:
  `llm_base_url` set → `openai`; else `ANTHROPIC_API_KEY` → `anthropic`; else
  `extractive`. Explicit `REGRAG_LLM_PROVIDER` overrides.
- **`generate.LLMGenerator`** owns the shared, provider-agnostic grounded prompt
  (the system prompt with citation + superseded-source rules, and the
  `_format_sources` block) and delegates the completion to whatever provider is
  wired. At call time a `ProviderError` **degrades to an extractive answer** with
  a one-line note, so a flaky endpoint never fails the request.
- **`build_generator(config)`** returns an `LLMGenerator` when a provider
  resolves, else the `ExtractiveGenerator`. A misconfigured *explicit* provider
  raises; `auto` quietly falls back.

### BYO embeddings too (`regrag/embeddings.py`)

- **`OpenAICompatibleEmbedder`** — `POST {base_url}/embeddings`, L2-normalised
  rows, same raw-HTTP approach; covers OpenAI and Ollama embedding models.
- `build_embedder(name, base_url=, model=, api_key=)` gained the `openai` branch;
  **`pipeline.embedder_for(config)`** threads the endpoint settings + env key
  through at every construction site (in-memory build, on-disk load, `build_index`).
  `VectorStore.load` now accepts an optional pre-built embedder so a config-backed
  backend survives a reload.

### Config surface (`regrag/config.py`)

New fields, all env-overridable: `llm_provider`, `llm_base_url`, `model` (shared
across providers; `REGRAG_LLM_MODEL` > `ANTHROPIC_MODEL` > default), `temperature`,
and the embeddings trio `embedder` / `embed_base_url` / `embed_model`. Secrets
stay in the environment.

### Verification

A local mock HTTP server (`http.server` in a thread) speaking the OpenAI chat and
embeddings shapes proved both adapters end-to-end — a grounded, correctly-cited
answer over `openai:mock-chat`, and retrieval running through a mock embeddings
endpoint — without needing Ollama or any network. Committed as
`tests/test_llm.py` (provider resolution, the adapter against a mock, and the
clear-error path); **12 tests pass**.

### Key takeaways

- **Program to an interface, not a vendor.** One `complete()` contract lets local,
  cloud, and no-model backends coexist with zero changes downstream.
- **One OpenAI-compatible HTTP adapter buys enormous reach** for a few lines of
  `urllib` — most of the local-runtime and cloud-gateway ecosystem speaks it.
- **Auto-detect from config, fail soft.** Resolve the provider from what's set,
  and degrade to the keyless fallback with a clear message when a choice breaks.
- **Keep secrets in the environment**, never in the config object (or git).
- **A mock server is enough to test a network adapter** deterministically and offline.
