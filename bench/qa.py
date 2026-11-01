#!/usr/bin/env python3
"""Run a fixed question set through the real pipeline and score the answers.

    .venv/bin/python bench/qa.py                      # current default model
    .venv/bin/python bench/qa.py --model models/3b    # another model dir
    .venv/bin/python bench/qa.py --limit 5 --out /tmp/x

Each question expects either a list of substrings (any one is enough) or the
string "refuse". Numeric expectations match any number within 5%, so
"260,644,372" satisfies "260 million".
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from lite_research.pipeline import Researcher  # noqa: E402
from lite_research.refine import coverage  # noqa: E402

# (question, expected substrings) or (question, "refuse")
CASES: list[tuple[str, list[str] | str]] = [
    ("what is the capital of france", ["paris"]),
    ("who wrote romeo and juliet", ["shakespeare"]),
    ("who painted the mona lisa", ["leonardo", "da vinci"]),
    ("what language is spoken in brazil", ["portuguese"]),
    ("what is the boiling point of water at sea level", ["100"]),
    ("what is the largest planet in the solar system", ["jupiter"]),
    ("who is the ceo of microsoft", ["nadella"]),
    ("who is imran khan", ["cricketer", "prime minister"]),
    ("who is donald trump", ["president", "businessman"]),
    ("who is elon musk", ["tesla", "spacex"]),
    ("who is sarim ahmed, the programmer", ["engineer", "developer", "software"]),
    ("who is imran khan the actor", ["actor", "bollywood"]),
    ("who won the 2022 fifa world cup", ["argentina"]),
    # 2023 census and recent projections are both acceptable answers.
    ("what is the population of pakistan", ["241.5 million", "260,644,372"]),
    ("what is openvino used for", ["intel", "inference", "deploy"]),
    ("who is imran khan and when was he born", ["5 october", "october 5"]),
    ("what is the capital of france and what is its population", ["paris"]),
    ("who is zzqx blorptar", "refuse"),
    ("flurblesnark 2026", "refuse"),
]

_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
_NUM = re.compile(
    r"(\d[\d,]*(?:\.\d+)?)\s*(thousand|million|billion|trillion)?", re.IGNORECASE
)


def _numbers(text: str) -> list[float]:
    out = []
    for digits, scale in _NUM.findall(text):
        try:
            value = float(digits.replace(",", ""))
        except ValueError:
            continue
        out.append(value * _SCALE.get(scale.lower(), 1.0))
    return out


def _matches(text: str, expected: str) -> bool:
    lowered = text.lower()
    if expected.lower() in lowered:
        return True
    target = _numbers(expected)
    if not target:
        return False
    return any(
        abs(found - target[0]) <= abs(target[0]) * 0.05 for found in _numbers(text)
    )


def run(model: str, out_dir: Path, limit: int | None, args: argparse.Namespace) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(model).name
    results = out_dir / f"{stem}.jsonl"
    results.write_text("")

    cases = CASES[:limit] if limit else CASES
    researcher = Researcher(
        model_dir=str(ROOT / model) if not Path(model).is_absolute() else model,
        max_sources=args.sources,
        max_evidence_tokens=args.evidence_tokens,
        max_answer_tokens=args.max_new_tokens,
        rephrase=args.rephrase,
        rag=args.rag,
    )
    rows: list[dict] = []

    try:
        for n, (question, expected) in enumerate(cases, 1):
            started = time.perf_counter()
            error = ""
            try:
                answer = researcher.ask(question)
            except Exception as exc:  # keep the batch going
                answer = None
                error = repr(exc)
            elapsed = time.perf_counter() - started

            if answer is None:
                row = {
                    "question": question,
                    "expected": expected,
                    "error": error,
                    "elapsed_s": round(elapsed, 1),
                    "ok": False,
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
                    "rag_terms": answer.rag_terms,
                    "reused": answer.reused,
                    "coverage": round(coverage(question, answer.evidence), 2)
                    if answer.evidence
                    else None,
                    "sources": [s.url for s in answer.sources],
                }

            rows.append(row)
            with results.open("a") as handle:
                handle.write(json.dumps(row) + "\n")
            print(
                f"[{n}/{len(cases)}] {'PASS' if row.get('ok') else 'FAIL'} "
                f"{elapsed:.0f}s | {question}",
                flush=True,
            )
    finally:
        researcher.close()

    times = sorted(row["elapsed_s"] for row in rows)
    generate = [
        row["timings"]["generate"]
        for row in rows
        if row.get("timings", {}).get("generate")
    ]
    summary = {
        "model": str(model),
        "questions": len(rows),
        "passed": sum(1 for row in rows if row.get("ok")),
        "pass_rate": round(sum(1 for row in rows if row.get("ok")) / len(rows), 3),
        "refused": sum(1 for row in rows if row.get("refused")),
        "rephrased": sum(1 for row in rows if row.get("queries")),
        "median_s": times[len(times) // 2],
        "total_s": round(sum(times), 1),
        "mean_generate_s": round(sum(generate) / len(generate), 1) if generate else None,
        "failures": [
            {
                "question": row["question"],
                "answer": row.get("answer", row.get("error")),
                "reason": row.get("reason"),
                "expected": row.get("expected"),
            }
            for row in rows
            if not row.get("ok")
        ],
    }
    summary_path = out_dir / f"{stem}-summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nraw: {results}\nsummary: {summary_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/qwen2.5-1.5b-ov-int4")
    parser.add_argument("--out", default="/tmp/opencode/bench", type=Path)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sources", type=int, default=5)
    parser.add_argument("--evidence-tokens", type=int, default=700)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--rephrase", choices=("auto", "always", "off"), default="auto")
    parser.add_argument("--rag", action="store_true", help="use model-generated query terms")
    args = parser.parse_args()
    run(args.model, args.out, args.limit, args)


if __name__ == "__main__":
    main()
