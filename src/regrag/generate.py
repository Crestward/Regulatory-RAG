"""Answer generation over retrieved context.

Two backends behind one `generate()` call:

- `LLMGenerator` — grounded generation over any BYO LLM provider (OpenAI-compatible
  local/cloud endpoint or the native Anthropic SDK; see `regrag.llm`).
- `ExtractiveGenerator` — a no-LLM fallback that stitches the top retrieved
  passages into a cited answer. Keeps the demo and the eval harness runnable
  offline, and acts as the retrieval-only baseline in ablations.

Both are instructed to (a) answer only from the provided context, (b) cite the
source section id inline as `[SECTION_ID]`, and (c) refuse to rely on a source
marked superseded. The superseded handling is what the trap evals check.
"""

from __future__ import annotations

from dataclasses import dataclass

from regrag.retrieve import Retrieved

SYSTEM_PROMPT = """You are a careful assistant that answers questions about UK \
financial regulation using only the FCA Handbook extracts provided to you.

Rules:
- Answer ONLY from the numbered sources given. If the sources do not contain the \
answer, say you cannot find it in the provided Handbook extracts. Do not use \
outside knowledge.
- Cite the section id of every source you rely on, inline, in square brackets, \
e.g. [PRIN 2.1].
- If a source is marked "status: superseded", do NOT present its rule as \
current. Point the user to the superseding section instead and say the old one \
no longer applies to in-scope business.
- Be concise and precise. Prefer the Handbook's own terms."""


def _format_sources(retrieved: list[Retrieved]) -> str:
    blocks = []
    for r in retrieved:
        c = r.chunk
        status = c.status
        if c.status == "superseded" and c.superseded_by:
            status = f"superseded (superseded_by: {c.superseded_by})"
        blocks.append(
            f"[Source {r.rank + 1}] section_id: {c.section_id} | "
            f"title: {c.title} | status: {status}\n{c.text}"
        )
    return "\n\n".join(blocks)


@dataclass(frozen=True)
class Generation:
    text: str
    backend: str  # "claude" | "extractive"


ABSTAIN_MESSAGE = "I cannot find an answer to this in the provided extracts."


def _clean_snippet(text: str) -> str:
    """First paragraph that starts like a real sentence (capital letter or digit),
    skipping the mid-sentence overlap fragment a chunk may begin with."""
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    for p in paras:
        if p[:1].isupper() or p[:1].isdigit():
            return p
    return paras[0] if paras else text.strip()


class ExtractiveGenerator:
    backend = "extractive"

    def generate(self, question: str, retrieved: list[Retrieved]) -> Generation:
        # The extractive baseline has no reliable, retriever-agnostic confidence
        # signal (fused RRF scores aren't on the cosine scale), so it only abstains
        # when retrieval returns nothing. Real out-of-scope abstention comes from
        # the LLM path (instructed in the system prompt) — see the abstention evals.
        if not retrieved:
            return Generation(ABSTAIN_MESSAGE, self.backend)
        current = [r for r in retrieved if r.chunk.is_current]
        shown = current or retrieved

        # One snippet per distinct section (first, cleanest chunk wins).
        lines: list[str] = []
        seen: set[str] = set()
        for r in shown:
            c = r.chunk
            if c.section_id in seen:
                continue
            seen.add(c.section_id)
            lines.append(f"{_clean_snippet(c.text)} [{c.section_id}]")
            if len(lines) == 2:
                break
        answer = " ".join(lines)

        # Only warn about a superseded source if it actually surfaced near the
        # top (rank < 3) — otherwise the note is noise for an unrelated query.
        superseded = [r for r in retrieved if not r.chunk.is_current and r.rank < 3]
        if superseded and current:
            s = superseded[0].chunk
            answer += (
                f"\n\nNote: {s.section_id} is superseded"
                + (f" by {s.superseded_by}" if s.superseded_by else "")
                + " and should not be relied on for in-scope business."
            )
        return Generation(answer, self.backend)


def _grounded_user_prompt(question: str, retrieved: list[Retrieved]) -> str:
    return (
        f"Question: {question}\n\n"
        f"Sources:\n{_format_sources(retrieved)}\n\n"
        "Answer the question using only these sources, with inline [section_id] "
        "citations (cite the full section_id exactly as shown)."
    )


class LLMGenerator:
    """Grounded generation over any BYO LLM provider.

    Provider-agnostic: it owns the shared system prompt and source formatting
    (citations + superseded-source rules) and delegates the actual completion to
    an `llm.LLMProvider`. If the provider errors at call time, it degrades to an
    extractive answer rather than failing the request.
    """

    def __init__(self, provider, max_tokens: int, temperature: float) -> None:
        self._provider = provider
        self._max_tokens = max_tokens
        self._temperature = temperature
        self.backend = provider.name

    def generate(self, question: str, retrieved: list[Retrieved]) -> Generation:
        from regrag.llm import ProviderError

        user = _grounded_user_prompt(question, retrieved)
        try:
            text = self._provider.complete(
                SYSTEM_PROMPT, user, self._max_tokens, self._temperature
            )
            return Generation(text, self.backend)
        except ProviderError as exc:  # pragma: no cover - network/runtime path
            fallback = ExtractiveGenerator().generate(question, retrieved)
            note = f"[{self.backend} unavailable: {exc}] "
            return Generation(note + fallback.text, "extractive(fallback)")


def build_generator(config):
    """Pick a generator from config: a BYO LLM provider if one resolves, else the
    offline extractive fallback. A misconfigured *explicit* provider surfaces its
    error; in 'auto' mode we quietly fall back."""
    from regrag.llm import ProviderError, build_provider

    try:
        provider = build_provider(config)
    except ProviderError:
        if config.llm_provider == "auto":
            return ExtractiveGenerator()
        raise
    if provider is None:
        return ExtractiveGenerator()
    return LLMGenerator(provider, config.max_tokens, config.temperature)
