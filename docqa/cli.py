"""Command line: docqa index | ask | chat."""

from __future__ import annotations

import argparse
import json
import sys

from .embedders import make_embedder
from .errors import DocQAError
from .generators import make_generator
from .rag import DEFAULT_TOP_K, answer_question, build_index, default_min_score
from .store import Index


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="docqa", description="Ask questions about PDF documents, with sources.")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("index", help="build an index from PDF files / directories")
    pi.add_argument("paths", nargs="+", help="PDF files or directories containing PDFs")
    pi.add_argument("--out", default="index.json", help="index file to write (default: index.json)")
    pi.add_argument("--embedder", choices=["hashing", "openai"], default=None,
                    help="default: $DOCQA_EMBEDDER or hashing (offline)")
    pi.add_argument("--chunk-chars", type=int, default=500)
    pi.add_argument("--overlap-chars", type=int, default=100)

    for name, helptext in (("ask", "ask one question"), ("chat", "interactive questions")):
        q = sub.add_parser(name, help=helptext)
        if name == "ask":
            q.add_argument("question")
        q.add_argument("--index", default="index.json")
        q.add_argument("--generator", choices=["extractive", "llm"], default=None,
                       help="default: $DOCQA_GENERATOR or extractive (offline, no LLM)")
        q.add_argument("-k", type=int, default=DEFAULT_TOP_K, help="chunks to retrieve")
        q.add_argument("--min-score", type=float, default=None,
                       help="abstain below this similarity (default: $DOCQA_MIN_SCORE or 0.15)")
        q.add_argument("--strict", action="store_true", help="fail (exit 3) if the index is stale")
        if name == "ask":
            q.add_argument("--json", action="store_true", help="machine-readable output")
    return p


def _load(args) -> Index:
    index = Index.load(args.index)
    stale = index.stale_files()
    if stale:
        print("WARNING: index may be stale (re-run `docqa index`):", file=sys.stderr)
        for s in stale:
            print(f"  - {s}", file=sys.stderr)
        if args.strict:
            raise SystemExit(3)
    return index


def _cmd_index(args) -> int:
    skipped: list[str] = []
    index = build_index(args.paths, make_embedder(args.embedder), args.chunk_chars, args.overlap_chars, skipped)
    for s in skipped:
        print(f"skipped: {s}", file=sys.stderr)
    index.save(args.out)
    pages = sum(s.pages for s in index.sources)
    print(f"Indexed {len(index.sources)} file(s), {pages} page(s), {len(index)} chunk(s) -> {args.out}")
    return 0


def _cmd_ask(args) -> int:
    index = _load(args)
    ans = answer_question(args.question, index, make_generator(args.generator), k=args.k, min_score=args.min_score)
    print(json.dumps(ans.to_dict(), indent=2, ensure_ascii=False) if args.json else ans.format())
    return 0


def _cmd_chat(args) -> int:
    index = _load(args)
    gen = make_generator(args.generator)
    thr = default_min_score() if args.min_score is None else args.min_score
    print(f"docqa chat ({gen.mode} mode, abstain below {thr:.2f}). Empty line or 'exit' to quit.")
    while True:
        try:
            q = input("? ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not q or q.lower() in {"exit", "quit"}:
            return 0
        try:
            print(answer_question(q, index, gen, k=args.k, min_score=thr).format())
        except DocQAError as exc:
            print(f"error: {exc}")
        print()


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return {"index": _cmd_index, "ask": _cmd_ask, "chat": _cmd_chat}[args.cmd](args)
    except DocQAError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
