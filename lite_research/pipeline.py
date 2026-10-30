from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import dataclass, field

from . import progress
from .compress import Pack, Source, compress
from .fetch import Fetcher
from .llm import FREEFORM_PROMPT, LocalLLM
from .search import search

REFUSAL = "I couldn't find a reliable answer in the sources."
_CITATION = re.compile(r"\[(\d+)\]")
_DANGLING = re.compile(r"\s*\[(?:\d+)?$")


def _tidy(text: str) -> str:
    """Drop a citation cut off by the token limit and end on a full sentence."""
    text = _DANGLING.sub("", text).strip()
    if text and text[-1] not in ".!?\"'":
        end = max(text.rfind("."), text.rfind("!"), text.rfind("?"))
        if end >= len(text) * 0.6:
            text = text[: end + 1].strip()
    return text


@dataclass
class Answer:
    text: str
    sources: list[Source]
    refused: bool
    timings: dict[str, float] = field(default_factory=dict)
    evidence: str = ""
    reason: str = ""  # "no_results" | "no_evidence" | "model_refused"


def _strip_sentinel(text: str) -> str:
    return re.sub(r"\s*NOT IN SOURCES\.?\s*$", "", text, flags=re.IGNORECASE).strip()


def _validate_citations(text: str, sources: list[Source]) -> str:
    valid = {s.n for s in sources}
    cited = {int(n) for n in _CITATION.findall(text)}
    if cited and not (cited & valid):
        text = _CITATION.sub("", text)
        text = re.sub(r"\s{2,}", " ", text).strip()
    return text


class Researcher:
    def __init__(
        self,
        model_dir: str = "models/qwen2.5-1.5b-ov-int4",
        device: str = "CPU",
        max_sources: int = 5,
        max_evidence_tokens: int = 700,
        max_answer_tokens: int = 64,
    ) -> None:
        self.max_sources = max_sources
        self.max_evidence_tokens = max_evidence_tokens
        self.max_answer_tokens = max_answer_tokens
        self.llm = LocalLLM(model_dir, device)
        self.fetcher = Fetcher()
        # Newest first; keeps earlier pulls browsable without hoarding pages.
        self.history: deque[tuple[str, Answer]] = deque(maxlen=5)

    def warmup(self) -> None:
        self.llm.warmup(self.max_answer_tokens)

    def close(self) -> None:
        self.fetcher.close()

    def __enter__(self) -> "Researcher":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def ask(self, question: str, use_search: bool = True) -> Answer:
        answer = self._ask(question, use_search)
        self.history.appendleft((question, answer))
        return answer

    def _ask(self, question: str, use_search: bool = True) -> Answer:
        timings: dict[str, float] = {}

        if not use_search:
            t = time.perf_counter()
            text = self.llm.answer(
                question,
                system=FREEFORM_PROMPT,
                max_new_tokens=self.max_answer_tokens,
            )
            timings["generate"] = time.perf_counter() - t
            return Answer(text, [], False, timings)

        t = time.perf_counter()
        results = search(question, max_results=self.max_sources)
        timings["search"] = time.perf_counter() - t

        pack: Pack | None = None
        if results:
            progress.status(f"Found {len(results)} results")
            t = time.perf_counter()
            docs = self.fetcher.fetch_all(results)
            timings["fetch"] = time.perf_counter() - t

            t = time.perf_counter()
            pack = compress(question, docs, max_tokens=self.max_evidence_tokens)
            timings["compress"] = time.perf_counter() - t

        if not pack:
            reason = "no_results" if not results else "no_evidence"
            return Answer(REFUSAL, [], True, timings, reason=reason)

        t = time.perf_counter()
        raw = self.llm.answer(
            f"EVIDENCE\n{pack.text}\n\nQUESTION: {question}",
            max_new_tokens=self.max_answer_tokens,
        )
        timings["generate"] = time.perf_counter() - t

        text = _validate_citations(_strip_sentinel(raw), pack.sources)
        text = _tidy(text)
        if not text or text.strip(". ").lower() == "not in sources":
            return Answer(
                REFUSAL, pack.sources, True, timings, pack.text, reason="model_refused"
            )

        return Answer(text, pack.sources, False, timings, pack.text)
