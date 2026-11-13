#!/usr/bin/env python3
"""Run the fixed question set through the experimental tool-use agent.

    .venv/bin/python bench/agent.py
    .venv/bin/python bench/agent.py --limit 5 --max-steps 4 --max-searches 2
    .venv/bin/python bench/agent.py --sweep 6:3:4,4:2:2,8:4:5

This is a test harness. The normal pipeline (``research.py`` and
``bench/qa.py``) is untouched.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

from lite_research import progress  # noqa: E402
from lite_research.agent import ResearchAgent  # noqa: E402
from lite_research.refine import coverage  # noqa: E402
from qa import CASES, _matches  # noqa: E402


def _chain(trace: list[dict]) -> str:
    parts: list[str] = []
    for item in trace:
        kind = item.get("action")
        arg = item.get("arg", "")
        if kind == "search":
            parts.append(f'search "{arg}"')
        elif kind == "auto_search":
            parts.append("auto-search")
        elif kind == "read":
            parts.append(f"read R{arg}")
        elif kind == "auto_read":
            parts.append(f"auto-read R{arg}")
        elif kind == "final":
            parts.append("final")
        elif kind == "forced_final":
            parts.append("forced-final")
        else:
            parts.append("invalid")
    return " → ".join(parts)


def _counts(trace: list[dict]) -> tuple[int, int, int]:
    model_turns = sum(
        1
        for item in trace
        if item.get("action") not in ("auto_read", "auto_search")
    )
    searches = sum(
        1 for item in trace if item.get("action") in ("search", "auto_search")
    )
    reads = sum(
        1
        for item in trace
        if item.get("action") in ("read", "auto_read")
        and "RESULT read R" in (item.get("observation") or "")
        and "could not read" not in (item.get("observation") or "")
        and "(already read)" not in (item.get("observation") or "")
    )
    return model_turns, searches, reads


def _run_config(
    model: str,
    out_dir: Path,
    cases: list[tuple[str, list[str] | str]],
    args: argparse.Namespace,
    max_steps: int,
    max_searches: int,
    max_reads: int,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = model if Path(model).is_absolute() else str(ROOT / model)
    stem = (
        f"{Path(model).name}-agent-s{max_steps}-q{max_searches}-r{max_reads}"
        f"-n{len(cases)}"
    )
    if args.tag:
        stem += f"-{args.tag}"
    results_path = out_dir / f"{stem}.jsonl"
    results_path.write_text("")

    def notice(message: str) -> None:
        progress.status(f"Agent · {message}")

    agent = ResearchAgent(
        model_dir=model_path,
        max_sources=args.sources,
        max_evidence_tokens=args.evidence_tokens,
        max_answer_tokens=args.max_new_tokens,
        rephrase=args.rephrase,
        rag=args.rag,
        max_steps=max_steps,
        max_searches=max_searches,
        max_reads=max_reads,
        search_results=args.search_results,
        read_tokens=args.read_tokens,
        action_tokens=args.action_tokens,
        max_seconds=args.max_seconds,
        on_action=notice,
    )
    rows: list[dict] = []

    try:
        for n, (question, expected) in enumerate(cases, 1):
            started = time.perf_counter()
            error = ""
            answer = None
            try:
                answer = agent.ask(question)
            except Exception as exc:  # keep the batch going
                error = repr(exc)
            elapsed = time.perf_counter() - started
            trace = list(agent.last_trace)
            steps, searches, reads = _counts(trace)

            if answer is None:
                row = {
                    "question": question,
                    "expected": expected,
                    "error": error,
                    "elapsed_s": round(elapsed, 1),
                    "ok": False,
                    "trace": trace,
                    "steps": steps,
                    "searches": searches,
                    "reads": reads,
                    "tool_calls": searches + reads,
                }
            else:
                if expected == "refuse":
                    ok = answer.refused
                else:
                    ok = (not answer.refused) and any(
                        _matches(answer.text, item) for item in expected
                    )
                row = {
                    "question": question,
                    "expected": expected,
                    "answer": answer.text,
                    "refused": answer.refused,
                    "reason": answer.reason,
                    "ok": ok,
                    "elapsed_s": round(elapsed, 1),
                    "timings": {k: round(v, 1) for k, v in answer.timings.items()},
                    "queries": answer.queries,
                    "coverage": round(coverage(question, answer.evidence), 2)
                    if answer.evidence
                    else None,
                    "sources": [s.url for s in answer.sources],
                    "trace": trace,
                    "steps": steps,
                    "searches": searches,
                    "reads": reads,
                    "tool_calls": searches + reads,
                }

            rows.append(row)
            with results_path.open("a") as handle:
                handle.write(json.dumps(row) + "\n")

            print(
                f"[{n}/{len(cases)}] {'PASS' if row.get('ok') else 'FAIL'} "
                f"{elapsed:.0f}s steps={steps} search={searches} read={reads} | "
                f"{question}",
                flush=True,
            )
            chain = _chain(trace)
            if chain:
                print(f"  actions: {chain}", flush=True)
            if answer is not None:
                print(f"  answer: {answer.text}", flush=True)
            elif error:
                print(f"  error: {error}", flush=True)
            if args.show_trace:
                for item in trace:
                    obs = (item.get("observation") or "").replace("\n", " | ")
                    print(
                        f"    {item.get('step')}. {item.get('action')} "
                        f"{item.get('arg', '')} :: {obs[:500]}",
                        flush=True,
                    )
    finally:
        agent.close()

    times = sorted(row["elapsed_s"] for row in rows)
    generate = [
        row["timings"]["generate"]
        for row in rows
        if row.get("timings", {}).get("generate")
    ]
    summary = {
        "model": str(model),
        "config": {
            "max_steps": max_steps,
            "max_searches": max_searches,
            "max_reads": max_reads,
            "search_results": args.search_results,
            "read_tokens": args.read_tokens,
            "action_tokens": args.action_tokens,
            "max_answer_tokens": args.max_new_tokens,
        },
        "questions": len(rows),
        "passed": sum(1 for row in rows if row.get("ok")),
        "pass_rate": round(
            sum(1 for row in rows if row.get("ok")) / len(rows), 3
        ) if rows else 0.0,
        "refused": sum(1 for row in rows if row.get("refused")),
        "median_s": times[len(times) // 2] if times else None,
        "total_s": round(sum(times), 1),
        "mean_generate_s": round(sum(generate) / len(generate), 1)
        if generate
        else None,
        "mean_steps": round(sum(row.get("steps", 0) for row in rows) / len(rows), 1)
        if rows
        else None,
        "mean_searches": round(
            sum(row.get("searches", 0) for row in rows) / len(rows), 1
        ) if rows else None,
        "mean_reads": round(sum(row.get("reads", 0) for row in rows) / len(rows), 1)
        if rows
        else None,
        "mean_tool_calls": round(
            sum(row.get("tool_calls", 0) for row in rows) / len(rows), 1
        ) if rows else None,
        "failures": [
            {
                "question": row["question"],
                "answer": row.get("answer", row.get("error")),
                "reason": row.get("reason"),
                "expected": row.get("expected"),
                "actions": _chain(row.get("trace", [])),
            }
            for row in rows
            if not row.get("ok")
        ],
    }
    summary_path = out_dir / f"{stem}-summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    print(f"\nraw: {results_path}\nsummary: {summary_path}", flush=True)
    return summary


def _parse_sweep(value: str) -> list[tuple[int, int, int]]:
    configs = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        bits = part.split(":")
        if len(bits) != 3:
            raise argparse.ArgumentTypeError(
                "expected steps:searches:reads, e.g. 6:3:4,4:2:2"
            )
        configs.append(tuple(int(bit) for bit in bits))
    return configs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/qwen3-1.7b-ov-int4")
    parser.add_argument("--out", default="/tmp/opencode/bench/agent", type=Path)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--only", default="", help="run questions containing this text")
    parser.add_argument("--tag", default="", help="suffix for the output files")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--max-searches", type=int, default=3)
    parser.add_argument("--max-reads", type=int, default=4)
    parser.add_argument(
        "--sweep",
        type=_parse_sweep,
        default=None,
        help="comma-separated steps:searches:reads configs; ignores the three flags above",
    )
    parser.add_argument("--search-results", type=int, default=4)
    parser.add_argument("--read-tokens", type=int, default=160)
    parser.add_argument("--action-tokens", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--sources", type=int, default=5)
    parser.add_argument("--evidence-tokens", type=int, default=700)
    parser.add_argument("--rephrase", choices=("auto", "always", "off"), default="auto")
    parser.add_argument("--rag", action="store_true")
    parser.add_argument("--max-seconds", type=float, default=0.0)
    parser.add_argument("--show-trace", action="store_true")
    args = parser.parse_args()

    cases = list(CASES)
    if args.only:
        needle = args.only.lower()
        cases = [case for case in cases if needle in case[0].lower()]
    if args.limit:
        cases = cases[: args.limit]
    if not cases:
        parser.error("no questions matched")

    configs = args.sweep or [(args.max_steps, args.max_searches, args.max_reads)]
    summaries = []
    for max_steps, max_searches, max_reads in configs:
        summaries.append(
            _run_config(
                args.model,
                args.out,
                cases,
                args,
                max_steps,
                max_searches,
                max_reads,
            )
        )
    if len(summaries) > 1:
        print("\nSummary:", flush=True)
        for summary in summaries:
            config = summary["config"]
            print(
                f"  s{config['max_steps']} q{config['max_searches']} "
                f"r{config['max_reads']}: {summary['passed']}/"
                f"{summary['questions']} ({summary['pass_rate']:.0%}) "
                f"median {summary['median_s']}s "
                f"generate {summary['mean_generate_s']}s "
                f"steps {summary['mean_steps']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
