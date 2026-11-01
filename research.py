#!/usr/bin/env python3
"""Local, web-grounded Q&A on CPU using a 1.7B int4 model via OpenVINO GenAI."""
from __future__ import annotations

import argparse
import json
import sys

from lite_research import browse, progress
from lite_research.pipeline import Answer, Researcher

HELP = """\
keys:
  Alt+F         follow-up mode on/off (keeps the conversation context)
  Alt+N         clear the context and leave follow-up mode
  Alt+S         show or hide the source list (toggles live)
  Alt+H         this help
  Alt+Q         quit

commands:
  1, 2, ...     read that source (scrolls in a pager, q to return)
  follow        same as Alt+F
  new           same as Alt+N
  sources, s    list the sources for the current answer
  sources on/off/toggle
                show or hide the source list under the answer
  url N         print a source URL
  open N        open a source in the default browser
  history, h    list the last few questions
  pick N        switch the current answer to history item N
  evidence      show or hide the evidence sent to the model
  help, ?       this list
  exit, quit, q leave
"""


def print_sources(answer: Answer) -> None:
    if not answer.sources:
        return
    print()
    print("Sources:")
    for source in answer.sources:
        print(f"  [{source.n}] {source.title} — {source.url}")


def print_answer(
    answer: Answer,
    show_evidence: bool = False,
    summary: str = "",
    show_sources: bool = True,
) -> None:
    print()
    print(answer.text)
    if answer.refused and answer.reason:
        if answer.reason == "no_results":
            query = answer.search_query
            if answer.search_failed:
                hint = (
                    f"search backends failed for {query!r}; try again or rephrase."
                    if query
                    else "search backends failed; try again."
                )
            elif query:
                hint = f"no search results for {query!r}; try rephrasing."
            else:
                hint = "no search results; try rephrasing."
        else:
            hint = {
                "no_evidence": "the pages had no usable text.",
                "model_refused": "the model judged the evidence insufficient.",
            }.get(answer.reason, answer.reason)
        print(f"  ({hint})")

    if summary:
        progress.done(f"  {summary}")

    if show_sources:
        print_sources(answer)

    if show_evidence and answer.queries:
        print()
        print("Extra searches used:")
        for query in answer.queries:
            print(f"  · {query}")

    if show_evidence and answer.evidence:
        print()
        print("Evidence sent to the model:")
        print(answer.evidence)


def summary_line(answer: Answer) -> str:
    if not answer.timings:
        return ""
    return f"answered in {sum(v for v in answer.timings.values() if isinstance(v, (int, float))):.1f}s"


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
                    "queries": answer.queries,
                    "search_query": answer.search_query,
                    "search_failed": answer.search_failed,
                    "timings": {k: round(v, 3) for k, v in answer.timings.items()},
                },
                indent=2,
            )
        )
    else:
        print_answer(
            answer,
            show_evidence=args.show_evidence,
            summary=summary_line(answer),
            show_sources=args.show_sources,
        )
    return answer


def _find_source(answer: Answer | None, n: int):
    if answer is None:
        return None
    return next((s for s in answer.sources if s.n == n), None)


def _show_history(researcher: Researcher) -> None:
    if not researcher.history:
        print("no earlier questions.")
        return
    print()
    for i, (question, answer) in enumerate(researcher.history, start=1):
        gave_up = " (no answer)" if answer.refused else ""
        print(f"  {i}. {question}{gave_up}")
    print()
    print("  'pick N' to browse that answer's sources.")


def _make_session(
    researcher: Researcher, args: argparse.Namespace, state: dict
) -> object | None:
    """A prompt_toolkit session with the pinned footer and Alt shortcuts."""
    if not sys.stdin.isatty():
        return None
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.application import run_in_terminal
        from prompt_toolkit.formatted_text import FormattedText
        from prompt_toolkit.key_binding import KeyBindings
    except ImportError:
        return None

    key_bindings = KeyBindings()

    async def _say(message: str) -> None:
        await run_in_terminal(lambda: print(message, flush=True))

    @key_bindings.add("escape", "f")
    async def _follow(event) -> None:  # noqa: ANN001
        on = researcher.follow()
        await _say(f"context: {'on' if on else 'off'}")

    @key_bindings.add("escape", "n")
    async def _new(event) -> None:  # noqa: ANN001
        researcher.new_thread()
        await _say("context cleared")

    @key_bindings.add("escape", "s")
    async def _sources(event) -> None:  # noqa: ANN001
        args.show_sources = not args.show_sources
        answer = state.get("answer")
        if args.show_sources and answer is not None and answer.sources:
            await run_in_terminal(lambda: print_sources(answer))
            await _say("sources: on")
        else:
            await _say(f"sources: {'on' if args.show_sources else 'off'}")

    @key_bindings.add("escape", "h")
    async def _help(event) -> None:  # noqa: ANN001
        await run_in_terminal(lambda: print(HELP, end=""))

    @key_bindings.add("escape", "q")
    async def _quit(event) -> None:  # noqa: ANN001
        event.app.exit(exception=EOFError)

    def footer() -> object:
        return FormattedText(
            [
                ("class:bottom-toolbar", f" context: {researcher.topic_label()}   "),
                (
                    "class:bottom-toolbar",
                    "\u2325f follow  \u2325n new  \u2325s sources  \u2325h help  \u2325q quit",
                ),
            ]
        )

    return PromptSession(key_bindings=key_bindings, bottom_toolbar=footer)


def repl(researcher: Researcher, args: argparse.Namespace) -> None:
    progress.clear()
    print("Local web research. Ask a question, or type 'help' for commands.")
    current: Answer | None = None
    current_question = ""
    state: dict = {"answer": None}
    session = _make_session(researcher, args, state)

    while True:
        try:
            progress.clear()
            state["answer"] = current
            if session is not None:
                line = session.prompt("\n> ").strip()
            else:
                line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        parts = line.lower().split()
        command = parts[0]

        if command in {"exit", "quit", "q"}:
            break
        if command in {"help", "?"}:
            print(HELP, end="")
            continue
        if command in {"follow", "f"}:
            on = researcher.follow()
            print(f"context: {'on' if on else 'off'}")
            continue
        if command in {"new", "reset"}:
            researcher.new_thread()
            print("context cleared")
            continue
        if command == "evidence":
            args.show_evidence = not args.show_evidence
            print(f"evidence display: {'on' if args.show_evidence else 'off'}")
            continue
        if command in {"sources", "s"}:
            if len(parts) > 1 and parts[1] in {"on", "off", "toggle"}:
                if parts[1] == "toggle":
                    args.show_sources = not args.show_sources
                else:
                    args.show_sources = parts[1] == "on"
                print(f"sources display: {'on' if args.show_sources else 'off'}")
                continue
            if current is None:
                print("ask something first.")
            elif not current.sources:
                print("this answer has no sources.")
            else:
                print_sources(current)
            continue
        if command in {"history", "h"}:
            _show_history(researcher)
            continue
        if command in {"pick", "p"}:
            if len(parts) < 2 or not parts[1].isdigit():
                print("usage: pick N   (see 'history')")
                continue
            index = int(parts[1])
            if not 1 <= index <= len(researcher.history):
                print(f"no history item {index}.")
                continue
            current_question, current = researcher.history[index - 1]
            print(f"\n{current_question}")
            print_answer(
                current,
                show_evidence=args.show_evidence,
                show_sources=args.show_sources,
            )
            continue

        source_commands = {"read", "r", "url", "open", "o"}
        if line.isdigit() or command in source_commands:
            if line.isdigit():
                index = int(line)
            else:
                index = (
                    int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
                )

            if index == 0:
                print(f"usage: {command} N   (see 'sources')")
                continue
            source = _find_source(current, index)
            if source is None:
                print(
                    "ask something first."
                    if current is None
                    else f"no source {index}."
                )
                continue
            if command == "url":
                print(source.url)
            elif command in {"open", "o"}:
                if browse.open_in_browser(source):
                    print(f"opened {source.url}")
                else:
                    print(f"could not open a browser; url: {source.url}")
            else:
                browse.read(source)
            continue

        try:
            current = ask(researcher, line, args)
            current_question = line
            if progress.is_tty() and not args.json and current.sources:
                last = current.sources[-1].n
                if last == 1:
                    print("  (type 1 to read the source, or 'help')")
                else:
                    print(f"  (type 1-{last} to read a source, or 'help')")
        except Exception as exc:  # keep the REPL alive
            progress.clear()
            print(f"error: {exc}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Answer questions from live web results using a local CPU model."
    )
    parser.add_argument("question", nargs="*", help="question; omit for interactive mode")
    parser.add_argument("--model", default="models/qwen3-1.7b-ov-int4")
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--sources", type=int, default=5, help="pages to fetch")
    parser.add_argument("--evidence-tokens", type=int, default=700)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--no-search", action="store_true")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--show-evidence", action="store_true")
    parser.add_argument(
        "--no-sources",
        action="store_true",
        help="hide the source list under each answer (Alt+S toggles it live)",
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--quiet", action="store_true", help="hide progress lines")
    parser.add_argument("--no-fire", action="store_true", help="keep the status line flat")
    parser.add_argument(
        "--demo-fire",
        action="store_true",
        help="show the startup fire without loading the model",
    )
    parser.add_argument(
        "--rephrase",
        choices=("auto", "always", "off"),
        default="auto",
        help="model-written search queries: only when needed, always, or never",
    )
    parser.add_argument(
        "--rag",
        action="store_true",
        help="use model-generated query terms for evidence retrieval",
    )
    args = parser.parse_args()
    args.show_sources = not args.no_sources

    progress.set_enabled(not args.quiet)
    progress.set_fire(not args.no_fire)
    if args.demo_fire:
        progress.demo_fire()
        return
    question = " ".join(args.question).strip()

    researcher = None
    try:
        researcher = Researcher(
            model_dir=args.model,
            device=args.device,
            max_sources=args.sources,
            max_evidence_tokens=args.evidence_tokens,
            max_answer_tokens=args.max_new_tokens,
            rephrase=args.rephrase,
            rag=args.rag,
        )
        if not question:
            if not args.no_warmup:
                researcher.warmup()
            repl(researcher, args)
        else:
            ask(researcher, question, args)
    except KeyboardInterrupt:
        # Ctrl-C mid-question should leave a clean prompt, not a traceback.
        progress.cool()
        print()
    finally:
        if researcher is not None:
            researcher.close()
        else:
            progress.cool()


if __name__ == "__main__":
    main()
