"""Compare several BYO models on the same corpus and eval set — the BYO payoff.

    python scripts/compare_models.py                       # uses evals/models.example.json
    python scripts/compare_models.py --models my.json --judge

Each model entry is a set of config overrides; the script runs the answer-quality
metrics (cites_gold, keyword_recall, groundedness, latency) over the golden set
and, with --judge, an LLM-judged correctness column. Prints a side-by-side table
with bootstrap CIs. Objective metrics need no keys; judging needs a provider
(set REGRAG_JUDGE_* for a fixed, ideally stronger, judge).

Models file: a JSON list of objects, e.g.
  [{"name": "extractive", "provider": "extractive"},
   {"name": "SmolLM2-360M", "provider": "transformers",
    "model": "HuggingFaceTB/SmolLM2-360M-Instruct"}]
Optional per-entry keys: base_url, embedder, retriever.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from regrag.config import Config
from regrag.corpus import load_documents
from regrag.pipeline import load_pipeline

from evals import metrics as metric
from evals.harness import evaluate_answers, load_jsonl

GOLD = load_jsonl(ROOT / "evals" / "golden" / "qa.jsonl")


def _cfg_for(base: Config, spec: dict) -> Config:
    return replace(
        base,
        llm_provider=spec.get("provider", "auto"),
        model=spec.get("model", base.model),
        llm_base_url=spec.get("base_url", ""),
        embedder=spec.get("embedder", base.embedder),
        retriever=spec.get("retriever", base.retriever),
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=str(ROOT / "evals" / "models.example.json"))
    parser.add_argument("--judge", action="store_true", help="Add an LLM-judged correctness column.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None, help="Only the first N questions (speed).")
    args = parser.parse_args()

    specs = json.loads(Path(args.models).read_text(encoding="utf-8"))
    gold = GOLD[: args.limit] if args.limit else GOLD
    base = Config.from_env()

    judge = None
    corpus_text: dict[str, str] = {}
    if args.judge:
        from evals.judge import build_judge, judge_answers
        judge = build_judge(base)
        corpus_text = {d.section_id: d.text for d in load_documents(base.corpus_dir)}
        if judge is None:
            print("[warn] no judge provider resolved (set REGRAG_JUDGE_* or a model); "
                  "skipping judge column.")

    rows = []
    for spec in specs:
        cfg = _cfg_for(base, spec)
        pipe = load_pipeline(cfg)
        answers = evaluate_answers(pipe, gold, args.top_k)
        row = {
            "name": spec["name"],
            "cites_gold": metric.bootstrap_ci([a["cites_gold"] for a in answers]),
            "keyword_recall": metric.bootstrap_ci([a["keyword_recall"] for a in answers]),
            "groundedness": metric.bootstrap_ci([a["groundedness"] for a in answers]),
            "latency_s": sum(a["latency_s"] for a in answers) / len(answers),
        }
        if judge is not None:
            from evals.judge import judge_answers
            jr = judge_answers(answers, gold, corpus_text, judge)
            row["judge_correct"] = metric.bootstrap_ci([j["judge_correct"] for j in jr])
        rows.append(row)
        print(f"  ...done: {spec['name']}")

    # Table
    cols = ["cites_gold", "keyword_recall", "groundedness"]
    if judge is not None:
        cols.append("judge_correct")
    header = "| model | " + " | ".join(cols) + " | latency_s |"
    print(f"\n### Model comparison (n={len(gold)})\n")
    print(header)
    print("|" + "---|" * (len(cols) + 2))
    for r in rows:
        cells = " | ".join(f"{r[c].mean:.3f} [{r[c].lo:.2f},{r[c].hi:.2f}]" for c in cols)
        print(f"| {r['name']} | {cells} | {r['latency_s']:.3f} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
