"""Command-line interface.

    regrag ask "What is the general prohibition under FSMA 2000?"
    regrag ask                     # interactive REPL
    regrag "…"                     # shorthand for `ask` (bare question)
    regrag ingest ./my-docs        # import a folder (md/txt/pdf) into a corpus
    regrag serve                   # launch the no-code web dashboard (localhost)
    regrag info                    # show the resolved backends + corpus stats
    regrag --version

Without an installed entry point, use `python -m regrag.cli …`.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from regrag import __version__
from regrag.config import Config
from regrag.pipeline import Answer, RagPipeline, load_pipeline

_SUBCOMMANDS = {"ask", "ingest", "info", "serve"}


def _print_answer(answer: Answer) -> None:
    print("\n" + answer.text.strip() + "\n")
    print("-" * 60)
    print(f"backend: {answer.backend}   citations: {', '.join(answer.citations) or '(none)'}")
    print("retrieved:")
    for r in answer.retrieved:
        flag = "" if r.chunk.is_current else "  [SUPERSEDED]"
        print(f"  {r.rank + 1}. {r.chunk.section_id:<28} score={r.score:.3f}{flag}")
    print()


def _banner(pipeline: RagPipeline, config: Config) -> None:
    print(f"[info] LLM backend: {pipeline.generator.backend}  |  embeddings: "
          f"{config.embedder}  |  corpus: {config.corpus_dir}", file=sys.stderr)
    if pipeline.generator.backend == "extractive":
        print("[info] No LLM configured — using the offline extractive answerer. "
              "Set REGRAG_LLM_BASE_URL (local/OpenAI-compatible) or ANTHROPIC_API_KEY.",
              file=sys.stderr)


def _repl(pipeline: RagPipeline) -> None:
    print("regrag — ask a question (Ctrl-D or 'quit' to exit).")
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


def _cmd_ask(args) -> int:
    config = Config.from_env()
    pipeline = load_pipeline(config, use_disk=args.disk)
    _banner(pipeline, config)
    if args.question:
        _print_answer(pipeline.answer(" ".join(args.question), args.top_k))
    else:
        _repl(pipeline)
    return 0


def _cmd_ingest(args) -> int:
    from regrag.sources.documents import import_folder

    out = Path(args.out)
    results = import_folder(Path(args.src), out, include_pdf=not args.no_pdf)
    print(f"Imported {len(results)} documents into {out}")
    print("\nNext:")
    print(f"  export REGRAG_CORPUS_DIR={out}      # Windows: set REGRAG_CORPUS_DIR={out}")
    print('  regrag ask "your question"')
    return 0


def _cmd_serve(args) -> int:
    from regrag.server import serve

    return serve(host=args.host, port=args.port)


def _cmd_info(args) -> int:
    config = Config.from_env()
    pipeline = load_pipeline(config)
    n_sections = len({c.section_id for c in pipeline.store.chunks})
    print("regrag configuration")
    print("-" * 20)
    print(f"  version        {__version__}")
    print(f"  LLM provider   {config.resolved_provider()}  (model: {config.model})")
    print(f"  llm_base_url   {config.llm_base_url or '(none)'}")
    print(f"  embeddings     {config.embedder}")
    print(f"  corpus_dir     {config.corpus_dir}")
    print(f"  documents      {n_sections} sections -> {len(pipeline.store.chunks)} chunks")
    print(f"  top_k          {config.top_k}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="regrag", description="Clone-and-run BYO-model RAG.")
    parser.add_argument("--version", action="version", version=f"regrag {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_ask = sub.add_parser("ask", help="Answer a question (or open a REPL).")
    p_ask.add_argument("question", nargs="*", help="Question to answer (omit for REPL).")
    p_ask.add_argument("--top-k", type=int, default=None, help="Chunks to retrieve.")
    p_ask.add_argument("--disk", action="store_true", help="Use a prebuilt on-disk index.")
    p_ask.set_defaults(func=_cmd_ask)

    p_ing = sub.add_parser("ingest", help="Import a folder of documents into a corpus.")
    p_ing.add_argument("src", help="Folder of .md/.txt/.pdf documents.")
    p_ing.add_argument("--out", default="data/imported", help="Output corpus dir.")
    p_ing.add_argument("--no-pdf", action="store_true", help="Skip PDF files.")
    p_ing.set_defaults(func=_cmd_ingest)

    p_srv = sub.add_parser("serve", help="Launch the no-code web dashboard (localhost).")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default localhost).")
    p_srv.add_argument("--port", type=int, default=8000, help="Port (default 8000).")
    p_srv.set_defaults(func=_cmd_serve)

    p_info = sub.add_parser("info", help="Show resolved backends and corpus stats.")
    p_info.set_defaults(func=_cmd_info)
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Backward-compatible shorthand: a bare question -> `ask`.
    if argv and argv[0] not in _SUBCOMMANDS and not argv[0].startswith("-"):
        argv = ["ask", *argv]

    parser = _build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "command", None):
        return _cmd_ask(argparse.Namespace(question=[], top_k=None, disk=False))
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
