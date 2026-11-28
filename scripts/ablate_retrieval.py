"""Ablate retrieval strategies on the eval set and print a comparison table.

    python scripts/ablate_retrieval.py              # retriever types
    python scripts/ablate_retrieval.py --chunks      # also sweep chunk size/overlap

Reports recall@5 and MRR with bootstrap CIs, separately for the dev and held-out
test splits. Pure-lexical retrievers (dense=tfidf, bm25, hybrid) run with no
dependencies; set REGRAG_EMBEDDER=local/openai to include a real dense model.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from regrag.config import Config
from regrag.pipeline import load_pipeline

from evals import metrics as metric
from evals.harness import evaluate_retrieval, load_jsonl

GOLD = load_jsonl(ROOT / "evals" / "golden" / "qa.jsonl")


def _split(results: list[dict], split: str) -> list[dict]:
    return [r for r in results if r.get("split") == split]


def _stat(results: list[dict], key: str) -> metric.Stat:
    return metric.bootstrap_ci([r[key] for r in results])


def _row(label: str, results: list[dict]) -> str:
    def cell(rs):
        return f"{_stat(rs, 'recall@k').mean:.3f} / {_stat(rs, 'mrr').mean:.3f}"
    dev, test = _split(results, "dev"), _split(results, "test")
    return (f"| {label:<22} | {cell(results)} | {cell(dev)} | {cell(test)} |")


def ablate_retrievers(base: Config, k: int) -> None:
    print(f"\n### Retriever ablation (recall@5 / MRR), embedder={base.embedder}\n")
    print("| retriever | all | dev | test |")
    print("|---|---|---|---|")
    for mode in ["dense", "bm25", "hybrid"]:
        cfg = replace(base, retriever=mode)
        pipe = load_pipeline(cfg)
        res = evaluate_retrieval(pipe, GOLD, k)
        print(_row(f"{mode} ({base.embedder})" if mode == "dense" else mode, res))


def ablate_chunks(base: Config, k: int) -> None:
    print(f"\n### Chunk-size ablation (recall@5 / MRR), retriever={base.retriever}\n")
    print("| chunk_size / overlap | all | dev | test |")
    print("|---|---|---|---|")
    for size, overlap in [(500, 100), (700, 120), (900, 150), (1200, 200)]:
        cfg = replace(base, chunk_size=size, chunk_overlap=overlap)
        pipe = load_pipeline(cfg)
        res = evaluate_retrieval(pipe, GOLD, k)
        print(_row(f"{size} / {overlap}", res))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--chunks", action="store_true", help="Also sweep chunk size/overlap.")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    base = Config.from_env()
    ablate_retrievers(base, args.top_k)
    if args.chunks:
        ablate_chunks(replace(base, retriever="hybrid"), args.top_k)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
