"""Validate the LLM-judge against the hand-labelled subset (judge/human agreement).

    REGRAG_JUDGE_PROVIDER=transformers REGRAG_JUDGE_MODEL=HuggingFaceTB/SmolLM2-360M-Instruct \
      python scripts/validate_judge.py

Runs the *extractive baseline* answers (deterministic — what the labels in
evals/judge_labels.jsonl were assigned against), judges them, and reports how
often the judge agrees with the human labels. A low number means: trust the
judge column less, or use a stronger judge.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from regrag.config import Config
from regrag.corpus import load_documents
from regrag.pipeline import load_pipeline

from evals.harness import evaluate_answers, load_jsonl
from evals.judge import build_judge, judge_answers, judge_vs_human

GOLD = load_jsonl(ROOT / "evals" / "golden" / "qa.jsonl")
LABELS = load_jsonl(ROOT / "evals" / "judge_labels.jsonl")


def main() -> int:
    base = Config.from_env()
    judge = build_judge(base)
    if judge is None:
        print("[error] no judge provider resolved. Set REGRAG_JUDGE_* (or a model).")
        return 1

    labelled_ids = {lab["id"] for lab in LABELS}
    gold_subset = [g for g in GOLD if g["id"] in labelled_ids]

    # Judge the deterministic extractive baseline (what the labels target).
    cfg = replace(base, llm_provider="extractive")
    pipe = load_pipeline(cfg)
    answers = evaluate_answers(pipe, gold_subset, base.top_k)
    corpus_text = {d.section_id: d.text for d in load_documents(base.corpus_dir)}
    judged = judge_answers(answers, gold_subset, corpus_text, judge)

    res = judge_vs_human(judged, LABELS)
    print(f"Judge: {judge.name}")
    print(f"Judge vs human agreement: {res['agreement']:.3f} (n={res['n']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
