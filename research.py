#!/usr/bin/env python3
"""Local, web-grounded Q&A on CPU using a 1.5B int4 model via OpenVINO GenAI."""
from __future__ import annotations

import argparse
import json
import sys

from lite_research import progress
from lite_research.pipeline import Answer, Researcher


def print_answer(
    answer: Answer, show_evidence: bool = False, summary: str = ""
) -> None:
    print()
    print(answer.text)
    if answer.refused and answer.reason:
        hints = {
            "no_results": "no search results; try rephrasing.",
            "no_evidence": "the pages had no usable text.",
            "model_refused": "the model judged the evidence insufficient.",
        }
        print(f"  ({hints.get(answer.reason, answer.reason)})")

    if summary:
        progress.done(f"  {summary}")

    if answer.sources:
        print()
        print("Sources:")
        for source in answer.sources:
            print(f"  [{source.n}] {source.title} — {source.url}")

    if show_evidence and answer.evidence:
        print()
        print("Evidence sent to the model:")
        print(answer.evidence)


def summary_line(answer: Answer) -> str:
    if not answer.timings:
        return ""
    return f"answered in {sum(answer.timings.values()):.1f}s"


def ask(researcher: Researcher, question: str, args: argparse.Namespace) -> Answer:
    answer = researcher.ask(question, use_search=not args.no_search)
    progress.clear()
    if args.json:
        print(
            json.dumps(
                {
                    "question": question,
                    "answer": answer.text,
                    "refused": answer.refused,
                    "reason": answer.reason,
                    "sources": [
                        {"n": s.n, "title": s.title, "url": s.url}
                        for s in answer.sources
                    ],
                    "timings": {k: round(v, 3) for k, v in answer.timings.items()},
                },
                indent=2,
            )
        )
    else:
        print_answer(
            answer, show_evidence=args.show_evidence, summary=summary_line(answer)
        )
    return answer


def repl(researcher: Researcher, args: argparse.Namespace) -> None:
    progress.clear()
    print("Local web research. Type a question, 'evidence' to toggle, or 'exit'.")
    while True:
        try:
            progress.clear()
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            break
        if question.lower() == "evidence":
            args.show_evidence = not args.show_evidence
            print(f"evidence display: {'on' if args.show_evidence else 'off'}")
            continue

        try:
            ask(researcher, question, args)
        except Exception as exc:  # keep the REPL alive
            progress.clear()
            print(f"error: {exc}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Answer questions from live web results using a local CPU model."
    )
    parser.add_argument("question", nargs="*", help="question; omit for interactive mode")
    parser.add_argument("--model", default="models/qwen2.5-1.5b-ov-int4")
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--sources", type=int, default=5, help="pages to fetch")
    parser.add_argument("--evidence-tokens", type=int, default=700)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--no-search", action="store_true")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--show-evidence", action="store_true")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--quiet", action="store_true", help="hide progress lines")
    args = parser.parse_args()

    progress.set_enabled(not args.quiet)
    question = " ".join(args.question).strip()

    researcher = Researcher(
        model_dir=args.model,
        device=args.device,
        max_sources=args.sources,
        max_evidence_tokens=args.evidence_tokens,
        max_answer_tokens=args.max_new_tokens,
    )

    try:
        if not question:
            if not args.no_warmup:
                researcher.warmup()
            repl(researcher, args)
        else:
            ask(researcher, question, args)
    finally:
        researcher.close()


if __name__ == "__main__":
    main()
