from __future__ import annotations

import re
import time
from collections import deque
from dataclasses import dataclass, field

from . import progress
from .compress import Pack, Source, compress
from .fetch import Fetcher
from .llm import FREEFORM_PROMPT, LocalLLM
from .refine import (
    coverage,
    fallback_queries,
    is_weak,
    looks_conversational,
    merge_results,
    parse_queries,
    split_questions,
)
from .search import search

REFUSAL = "I couldn't find a reliable answer in the sources."
_CITATION = re.compile(r"\[(\d+)\]")
_DANGLING = re.compile(r"\s*\[(?:\d+)?$")

# Extra searches are a rescue path, not the main one: stay on the two engines
# that usually work so three queries cannot turn into 15 failed requests.
EXTRA_BACKENDS = ("auto", "duckduckgo")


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
    queries: list[str] = field(default_factory=list)
    rag_terms: list[str] = field(default_factory=list)


def _strip_sentinel(text: str) -> str:
    """Return "" only when the whole answer is the refusal sentinel.

    A partial answer may legitimately end with "not in sources" for the part
    that wasn't covered, so the sentinel must not be trimmed mid-answer.
    """
    bare = re.sub(r"[^a-z ]", "", text.lower()).strip()
    bare = re.sub(r"\s+", " ", bare)
    if bare == "not in sources":
        return ""

    # A multi-part answer where every part is missing is still a refusal.
    lines = [
        re.sub(r"^\s*\d+[).]\s*", "", line).strip(" .")
        for line in text.splitlines()
    ]
    lines = [line for line in lines if line]
    if lines and all(
        re.sub(r"[^a-z ]", "", line.lower()).strip() == "not in sources"
        for line in lines
    ):
        return ""
    return text.strip()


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
        rephrase: str = "auto",
        rag: bool = False,
    ) -> None:
        self.max_sources = max_sources
        self.max_evidence_tokens = max_evidence_tokens
        self.max_answer_tokens = max_answer_tokens
        self.rephrase = rephrase
        self.rag = rag
        self.max_extra_queries = 2
        self.max_extra_pages = 3
        self.llm = LocalLLM(model_dir, device)
        self.fetcher = Fetcher()
        # Newest first; keeps earlier pulls browsable without hoarding pages.
        self.history: deque[tuple[str, Answer]] = deque(maxlen=5)

    def warmup(self) -> None:
        self.llm.warmup(self.max_answer_tokens)

    def close(self) -> None:
        self.fetcher.close()
        progress.cool()

    def __enter__(self) -> "Researcher":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def ask(self, question: str, use_search: bool = True) -> Answer:
        answer = self._ask(question, use_search)
        self.history.appendleft((question, answer))
        return answer

    def _ask(self, question: str, use_search: bool = True) -> Answer:
        # The fire is only for model runs; search/fetch/compress use a spinner.
        progress.set_fire_allowed(False)
        timings: dict[str, float] = {}
        rag_terms: list[str] = []

        if not use_search:
            t = time.perf_counter()
            text = self.llm.answer(
                question,
                system=FREEFORM_PROMPT,
                max_new_tokens=self.max_answer_tokens,
                stream=True,
            )
            timings["generate"] = time.perf_counter() - t
            return Answer(text, [], False, timings)

        # A chatty question is rephrased before searching; a plain one is only
        # rephrased if the first attempt turns out weak.
        queries: list[str] = []
        wrote_queries = False
        if self.rephrase == "always" or (
            self.rephrase == "auto" and looks_conversational(question)
        ):
            queries = self._write_queries(question, timings)
            wrote_queries = True

        t = time.perf_counter()
        results = search(question, max_results=self.max_sources)
        timings["search"] = time.perf_counter() - t

        pack: Pack | None = None
        docs: list = []
        if results:
            progress.status(f"Found {len(results)} results")
            t = time.perf_counter()
            docs = self.fetcher.fetch_all(results)
            timings["fetch"] = time.perf_counter() - t

            t = time.perf_counter()
            if self.rag:
                rag_terms = self.llm.generate_query_terms(question)
                terms = rag_terms
                pack = compress(
                    question,
                    docs,
                    max_tokens=self.max_evidence_tokens,
                    query_terms=terms,
                )
            else:
                pack = compress(question, docs, max_tokens=self.max_evidence_tokens)
            timings["compress"] = time.perf_counter() - t

        extend = bool(queries)
        if self.rephrase != "off" and not extend and not wrote_queries:
            weak = self.rephrase == "always" or is_weak(question, results, docs, pack)
            if weak:
                queries = self._write_queries(question, timings)
                extend = bool(queries)

        if extend:
            t = time.perf_counter()
            groups = []
            for query in queries[: self.max_extra_queries]:
                progress.status(f"Searching: {query}")
                groups.append(search(query, max_results=3, backends=EXTRA_BACKENDS))
            timings["search"] = timings.get("search", 0.0) + time.perf_counter() - t

            extra = sum(len(group) for group in groups)
            if extra:
                progress.status(f"Found {extra} extra results")
            merged = merge_results(
                [results, *groups],
                max_results=self.max_sources + self.max_extra_pages,
            )
            tried = {r.url for r in results}
            fresh = [r for r in merged if r.url not in tried][: self.max_extra_pages]
            if fresh:
                noun = "page" if len(fresh) == 1 else "pages"
                progress.status(f"Trying {len(fresh)} more {noun}")
                t = time.perf_counter()
                extra_docs = self.fetcher.fetch_all(fresh)
                timings["fetch"] = timings.get("fetch", 0.0) + time.perf_counter() - t

                t = time.perf_counter()
                if self.rag:
                    terms = self.llm.generate_query_terms(question)
                    better = compress(
                        question,
                        docs + extra_docs,
                        max_tokens=self.max_evidence_tokens,
                        query_terms=terms,
                    )
                else:
                    better = compress(
                        question, docs + extra_docs, max_tokens=self.max_evidence_tokens
                    )
                timings["compress"] = (
                    timings.get("compress", 0.0) + time.perf_counter() - t
                )
                if better and (
                    pack is None
                    or (
                        better.score > pack.score
                        and coverage(question, better.text)
                        >= coverage(question, pack.text)
                    )
                ):
                    pack = better
            if merged:
                results = merged

        if not pack:
            reason = "no_results" if not results else "no_evidence"
            return Answer(
                REFUSAL, [], True, timings, reason=reason, queries=queries,
                rag_terms=rag_terms,
            )

        t = time.perf_counter()
        parts = split_questions(question)
        user_content = f"EVIDENCE\n{pack.text}\n\nQUESTION: {question}"
        if parts:
            listed = "\n".join(f"{i}) {part}" for i, part in enumerate(parts, 1))
            user_content = (
                f"{user_content}\nPARTS:\n{listed}\n"
                "Answer each numbered part on its own line, starting with its number. "
                "If a part is not answered by the evidence, write 'not in sources' on that line."
            )
        raw = self.llm.answer(
            user_content,
            max_new_tokens=self.max_answer_tokens,
            stream=True,
        )
        timings["generate"] = time.perf_counter() - t

        text = _validate_citations(_strip_sentinel(raw), pack.sources)
        text = _tidy(text)
        if not text:
            return Answer(
                REFUSAL,
                pack.sources,
                True,
                timings,
                pack.text,
                reason="model_refused",
                queries=queries,
                rag_terms=rag_terms,
            )

        return Answer(
            text, pack.sources, False, timings, pack.text, queries=queries,
            rag_terms=rag_terms,
        )

    def _write_queries(self, question: str, timings: dict[str, float]) -> list[str]:
        """One model call, at most once per question."""
        t = time.perf_counter()
        raw = self.llm.write_queries(question)
        timings["queries"] = time.perf_counter() - t

        queries = parse_queries(raw, question, limit=self.max_extra_queries)
        if not queries:
            queries = fallback_queries(question, limit=self.max_extra_queries)
        # Searching the original wording again buys nothing.
        original = " ".join(question.lower().split()).strip(" ?.!")
        queries = [
            q for q in queries if " ".join(q.lower().split()).strip(" ?.!") != original
        ]
        if queries:
            noun = "search" if len(queries) == 1 else "searches"
            progress.status(f"Trying {len(queries)} better {noun}")
        return queries
