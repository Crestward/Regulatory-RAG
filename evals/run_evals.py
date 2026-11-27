"""Run the full eval suite and report results with bootstrap confidence intervals.

    python -m evals.run_evals                 # full suite at the configured top_k
    python -m evals.run_evals --ablate-k 1 3 5 8   # retrieval ablation over top_k
    python -m evals.run_evals --write         # also persist a JSON + markdown run

Scores retrieval, answers, and traps separately (see evals/harness.py). Runs
fully offline with the extractive answerer; set ANTHROPIC_API_KEY to score real
Claude-generated answers.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from regrag.config import Config
from regrag.pipeline import load_pipeline

from evals import metrics as metric
from evals.harness import (
    evaluate_answers,
    evaluate_retrieval,
    evaluate_traps,
    load_jsonl,
)

EVAL_DIR = Path(__file__).resolve().parent
GOLD = EVAL_DIR / "golden" / "qa.jsonl"
TRAPS = EVAL_DIR / "traps" / "traps.jsonl"


def _agg(results: list[dict], keys: list[str]) -> dict[str, metric.Stat]:
    return {key: metric.bootstrap_ci([r[key] for r in results]) for key in keys}


def _print_block(title: str, stats: dict[str, metric.Stat]) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    width = max(len(k) for k in stats)
    for name, stat in stats.items():
        print(f"  {name:<{width}}  {stat}")


def run(config: Config, k: int) -> dict:
    pipeline = load_pipeline(config)
    gold = load_jsonl(GOLD)
    traps = load_jsonl(TRAPS)

    retrieval = evaluate_retrieval(pipeline, gold, k)
    answers = evaluate_answers(pipeline, gold, k)
    trap_res = evaluate_traps(pipeline, traps, k)

    retrieval_stats = _agg(retrieval, ["recall@k", "hit@k", "mrr"])
    answer_stats = _agg(answers, ["groundedness", "cites_gold", "keyword_recall"])
    trap_stats = _agg(trap_res, ["trap_pass", "cites_gold", "flagged_superseded"])

    backend = answers[0]["backend"] if answers else "n/a"
    print(f"\n=== regrag eval @ top_k={k} | embedder={config.embedder} | "
          f"answerer={backend} ===")
    _print_block(f"Retrieval (n={len(gold)})", retrieval_stats)
    _print_block(f"Answers (n={len(gold)})", answer_stats)
    _print_block(f"Traps (n={len(traps)})", trap_stats)

    def _flatten(stats: dict[str, metric.Stat]) -> dict[str, dict]:
        return {k: {"mean": s.mean, "lo": s.lo, "hi": s.hi, "n": s.n} for k, s in stats.items()}

    return {
        "top_k": k,
        "embedder": config.embedder,
        "answerer": backend,
        "retrieval": _flatten(retrieval_stats),
        "answers": _flatten(answer_stats),
        "traps": _flatten(trap_stats),
        "per_item": {"retrieval": retrieval, "answers": answers, "traps": trap_res},
    }


def ablate(config: Config, ks: list[int]) -> None:
    print("\n### Retrieval ablation over top_k (recall@k / hit@k / MRR)")
    pipeline = load_pipeline(config)
    gold = load_jsonl(GOLD)
    print(f"{'k':>3} | {'recall@k':>22} | {'hit@k':>22} | {'mrr':>22}")
    for k in ks:
        res = evaluate_retrieval(pipeline, gold, k)
        rc = metric.bootstrap_ci([r["recall@k"] for r in res])
        ht = metric.bootstrap_ci([r["hit@k"] for r in res])
        mr = metric.bootstrap_ci([r["mrr"] for r in res])
        print(f"{k:>3} | {str(rc):>22} | {str(ht):>22} | {str(mr):>22}")


def write_run(summary: dict) -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = EVAL_DIR / "runs" / ts
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "results.md").write_text(_markdown_table(summary), encoding="utf-8")
    print(f"\n[written] {out / 'results.json'}")
    return out


def _markdown_table(s: dict) -> str:
    def rows(section: dict) -> str:
        return "\n".join(
            f"| {name} | {v['mean']:.3f} | [{v['lo']:.3f}, {v['hi']:.3f}] | {v['n']} |"
            for name, v in section.items()
        )

    return (
        f"# regrag eval results\n\n"
        f"- top_k: **{s['top_k']}** · embedder: **{s['embedder']}** · "
        f"answerer: **{s['answerer']}**\n\n"
        f"## Retrieval\n\n| metric | mean | 95% CI | n |\n|---|---|---|---|\n"
        f"{rows(s['retrieval'])}\n\n"
        f"## Answers\n\n| metric | mean | 95% CI | n |\n|---|---|---|---|\n"
        f"{rows(s['answers'])}\n\n"
        f"## Traps\n\n| metric | mean | 95% CI | n |\n|---|---|---|---|\n"
        f"{rows(s['traps'])}\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the regrag eval suite.")
    parser.add_argument("--top-k", type=int, default=None, help="Override retrieval top_k.")
    parser.add_argument("--ablate-k", type=int, nargs="+", default=None,
                        help="Run a retrieval ablation over these top_k values.")
    parser.add_argument("--write", action="store_true", help="Persist the run under evals/runs/.")
    args = parser.parse_args(argv)

    config = Config.from_env()
    k = args.top_k or config.top_k

    if args.ablate_k:
        ablate(config, args.ablate_k)
        return 0

    summary = run(config, k)
    if args.write:
        write_run(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
