"""Command-line interface: ask one-off questions or open an interactive loop.

    regrag "What are the FCA Principles for Businesses?"
    regrag            # interactive REPL
    python -m regrag.cli "..."   # equivalent, without installing the entry point
"""

from __future__ import annotations

import argparse
import sys

from regrag.config import Config
from regrag.pipeline import Answer, RagPipeline, load_pipeline


def _print_answer(answer: Answer) -> None:
    print("\n" + answer.text.strip() + "\n")
    print("-" * 60)
    print(f"backend: {answer.backend}   citations: {', '.join(answer.citations) or '(none)'}")
    print("retrieved:")
    for r in answer.retrieved:
        flag = "" if r.chunk.is_current else "  [SUPERSEDED]"
        print(f"  {r.rank + 1}. {r.chunk.section_id:<12} score={r.score:.3f}{flag}")
    print()


def _repl(pipeline: RagPipeline) -> None:
    print("regrag — ask a question about the FCA Handbook (Ctrl-D or 'quit' to exit).")
    while True:
        try:
            q = input("\n> ").strip()
        except EOFError:
            print()
            break
        if not q:
            continue
        if q.lower() in {"quit", "exit"}:
            break
        _print_answer(pipeline.answer(q))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Regulatory-RAG over the FCA Handbook.")
    parser.add_argument("question", nargs="*", help="Question to answer (omit for REPL).")
    parser.add_argument("--top-k", type=int, default=None, help="Chunks to retrieve.")
    parser.add_argument("--disk", action="store_true", help="Use a prebuilt on-disk index.")
    args = parser.parse_args(argv)

    config = Config.from_env()
    pipeline = load_pipeline(config, use_disk=args.disk)

    print(f"[info] LLM backend: {pipeline.generator.backend}  |  embeddings: {config.embedder}",
          file=sys.stderr)
    if pipeline.generator.backend == "extractive":
        print("[info] No LLM configured — using the offline extractive answerer. "
              "Set REGRAG_LLM_BASE_URL (local/OpenAI-compatible) or ANTHROPIC_API_KEY.",
              file=sys.stderr)

    if args.question:
        _print_answer(pipeline.answer(" ".join(args.question), args.top_k))
    else:
        _repl(pipeline)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
