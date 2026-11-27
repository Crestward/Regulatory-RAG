"""Answer generation over retrieved context.

Two backends behind one `generate()` call:

- `ClaudeGenerator` — grounded generation via the Anthropic SDK. Used when
  ANTHROPIC_API_KEY is set.
- `ExtractiveGenerator` — a no-LLM fallback that stitches the top retrieved
  passages into a cited answer. Keeps the demo and the eval harness runnable
  offline, and acts as the retrieval-only baseline in ablations.

Both are instructed to (a) answer only from the provided context, (b) cite the
source section id inline as `[SECTION_ID]`, and (c) refuse to rely on a source
marked superseded. The superseded handling is what the trap evals check.
"""

from __future__ import annotations

import os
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


class ExtractiveGenerator:
    backend = "extractive"

    def generate(self, question: str, retrieved: list[Retrieved]) -> Generation:
        if not retrieved:
            return Generation(
                "I cannot find an answer in the provided Handbook extracts.",
                self.backend,
            )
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
            snippet = c.text.split("\n\n")[0].strip()
            lines.append(f"{snippet} [{c.section_id}]")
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


class ClaudeGenerator:
    backend = "claude"

    def __init__(self, model: str, max_tokens: int) -> None:
        import anthropic  # imported lazily so the dep stays optional

        self._client = anthropic.Anthropic()
        self._model = model
        self._max_tokens = max_tokens

    def generate(self, question: str, retrieved: list[Retrieved]) -> Generation:
        user = (
            f"Question: {question}\n\n"
            f"Sources:\n{_format_sources(retrieved)}\n\n"
            "Answer the question using only these sources, with inline [section_id] "
            "citations."
        )
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(b.text for b in resp.content if b.type == "text").strip()
        return Generation(text, self.backend)


def build_generator(model: str, max_tokens: int):
    """Pick the generator from the environment: Claude if a key is set, else extractive."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return ClaudeGenerator(model, max_tokens)
        except Exception:  # pragma: no cover - fall back if SDK/import fails
            return ExtractiveGenerator()
    return ExtractiveGenerator()
