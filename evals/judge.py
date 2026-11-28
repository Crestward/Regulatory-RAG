"""LLM-judge for answer correctness — the metric keyword-overlap can't capture.

A judge model reads the question, the model's answer, and the gold reference
text, and decides CORRECT / INCORRECT. Use any provider; a stronger judge than
the answerer is recommended (set `REGRAG_JUDGE_*`). Because an LLM judge is
itself fallible, `judge_vs_human` measures its agreement against a small
hand-labelled subset so you know how much to trust it.
"""

from __future__ import annotations

import os
import re

JUDGE_SYSTEM = (
    "You are a strict grader for a retrieval-augmented QA system about UK "
    "financial law. You are given a QUESTION, a REFERENCE excerpt (the correct "
    "source), and an ANSWER. Decide whether the ANSWER is factually correct and "
    "supported by the REFERENCE. Reply with exactly one word on the first line: "
    "CORRECT or INCORRECT."
)


class LLMJudge:
    def __init__(self, provider, max_tokens: int = 16):
        self._provider = provider
        self._max_tokens = max_tokens
        self.name = provider.name

    def score(self, question: str, answer: str, reference: str) -> float:
        user = (
            f"QUESTION: {question}\n\nREFERENCE:\n{reference[:1500]}\n\n"
            f"ANSWER:\n{answer[:1500]}\n\nVerdict (CORRECT or INCORRECT):"
        )
        try:
            verdict = self._provider.complete(JUDGE_SYSTEM, user, self._max_tokens, 0.0)
        except Exception:
            return 0.0
        # First CORRECT/INCORRECT token wins; default to INCORRECT if unclear.
        m = re.search(r"\b(correct|incorrect)\b", verdict, re.I)
        return 1.0 if (m and m.group(1).lower() == "correct") else 0.0


def build_judge(config):
    """A judge provider from REGRAG_JUDGE_* if set, else the main answerer provider.
    Returns None when no provider resolves (judging is then skipped)."""
    from regrag.llm import (
        AnthropicProvider,
        OpenAICompatibleProvider,
        TransformersProvider,
        build_provider,
    )

    jprov = os.environ.get("REGRAG_JUDGE_PROVIDER")
    jmodel = os.environ.get("REGRAG_JUDGE_MODEL")
    jbase = os.environ.get("REGRAG_JUDGE_BASE_URL")
    key = os.environ.get("REGRAG_JUDGE_API_KEY") or os.environ.get("OPENAI_API_KEY")
    try:
        if jbase and jmodel:
            return LLMJudge(OpenAICompatibleProvider(jbase, jmodel, key))
        if jprov == "transformers" and jmodel:
            return LLMJudge(TransformersProvider(jmodel))
        if jprov == "anthropic" and jmodel:
            return LLMJudge(AnthropicProvider(jmodel))
        provider = build_provider(config)
        return LLMJudge(provider) if provider is not None else None
    except Exception:
        return None


def judge_answers(answers: list[dict], gold: list[dict], corpus_text: dict[str, str],
                  judge: LLMJudge) -> list[dict]:
    """Grade each answer against its gold section's text."""
    by_id = {g["id"]: g for g in gold}
    out = []
    for a in answers:
        g = by_id.get(a["id"], {})
        ref = " ".join(corpus_text.get(sid, "") for sid in g.get("gold_section_ids", []))
        question = g.get("question", "")
        out.append({"id": a["id"], "judge_correct": judge.score(question, a["answer"], ref)})
    return out


def judge_vs_human(judge_results: list[dict], labels: list[dict]) -> dict:
    """Agreement between judge verdicts and a hand-labelled subset.
    labels: [{id, label: "correct"|"incorrect"}]."""
    jmap = {j["id"]: j["judge_correct"] for j in judge_results}
    agree = total = 0
    for lab in labels:
        if lab["id"] not in jmap:
            continue
        human = 1.0 if lab["label"].lower() == "correct" else 0.0
        total += 1
        agree += int(jmap[lab["id"]] == human)
    return {"agreement": agree / total if total else 0.0, "n": total}
