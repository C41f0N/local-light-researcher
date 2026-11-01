from __future__ import annotations

import re
import sys
import time
from collections import deque
from dataclasses import dataclass, field

from . import progress
from .compress import Pack, Source, compress, tokenize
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

# Follow-up signals: anaphora or an opener that continues the previous turn.
_ANAPHORA = re.compile(
    r"\b(?:that|this|it|its|they|them|their|those|these|he|she|him|her|his|"
    r"same|above|former|latter)\b",
    re.IGNORECASE,
)
_FOLLOW_OPENER = re.compile(
    r"^\s*(?:and|also|then|what about|how about|what of)\b", re.IGNORECASE
)

# Follow-up glue that carries no retrieval signal; stripping it keeps the
# coverage check from penalising natural phrasing.
_CONTEXT_GLUE = {"about", "and", "also", "then", "same", "above", "what", "how"}


def _followup_coverage(question: str, evidence: str) -> float:
    """Coverage of the follow-up's content words, ignoring glue."""
    words = [w for w in tokenize(question) if w not in _CONTEXT_GLUE]
    if not words:
        return 1.0
    found = set(tokenize(evidence))
    total = sum(len(w) for w in words)
    hit = sum(len(w) for w in words if w in found)
    return hit / total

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
    reused: bool = False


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
        # Explicit conversation thread for follow-up questions. Off by default;
        # Alt+F turns it on and Alt+N clears it.
        self.thread: list[tuple[str, str]] = []
        self.thread_on = False
        self.thread_tokens = 0
        self._thread_warned = 0
        # Full documents from the last search, re-searched for a follow-up
        # before deciding to go out to the web again.
        self.last_docs: list = []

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
        if self.thread_on and not answer.refused:
            self._remember(question, answer.text)
            if (
                self.thread_tokens >= 400
                and self.thread_tokens >= self._thread_warned + 100
            ):
                self._thread_warned = self.thread_tokens
                print(
                    f"  context is ~{self.thread_tokens} tokens "
                    f"(~{self.thread_tokens // 24}s extra per question); "
                    "Alt+N to clear it",
                    file=sys.stderr,
                    flush=True,
                )
        return answer

    # -- conversation thread -------------------------------------------------
    def follow(self) -> bool:
        """Toggle follow-up mode; returns the new state.

        Turning it on adopts the last answer as the first turn, so the very
        first follow-up already has context (the user asks a standalone
        question, then presses Alt+F).
        """
        self.thread_on = not self.thread_on
        if self.thread_on and not self.thread and self.history:
            question, answer = self.history[0]
            if not answer.refused:
                self._remember(question, answer.text)
        return self.thread_on

    def new_thread(self) -> None:
        """Forget the conversation and leave follow-up mode."""
        self.thread.clear()
        self.thread_on = False
        self.thread_tokens = 0
        self._thread_warned = 0

    def _remember(self, question: str, answer: str) -> None:
        self.thread.append((question, answer))
        self.thread_tokens = self.llm._count(self._thread_context())

    def _thread_context(self) -> str:
        lines = []
        for q, a in self.thread:
            lines.append(f"Q: {q}")
            lines.append(f"A: {a}")
        return "\n".join(lines)

    def _thread_topic(self) -> str:
        """A few content words from the thread's first question."""
        if not self.thread:
            return ""
        words = tokenize(self.thread[0][0])
        return " ".join(words[:4])

    def topic_label(self) -> str:
        """Footer label: topic, turns, token estimate, warning."""
        if not self.thread_on:
            return "off"
        if not self.thread:
            return "on · waiting for the first answer"
        topic = self._thread_topic() or "thread"
        turns = len(self.thread)
        noun = "turn" if turns == 1 else "turns"
        label = f"{topic} · {turns} {noun} · ~{self.thread_tokens} tokens"
        if self.thread_tokens >= 400:
            label += " ⚠"
        return label

    def _looks_like_new_topic(self, question: str) -> bool:
        """True when a question clearly leaves the current thread's subject."""
        if not self.thread:
            return False
        if _ANAPHORA.search(question) or _FOLLOW_OPENER.search(question):
            return False
        thread_words = set(tokenize(" ".join(q for q, _ in self.thread)))
        q_words = set(tokenize(question))
        return bool(q_words) and not (q_words & thread_words)

    def _condense_query(self, question: str) -> str:
        """Turn a follow-up into a standalone search query."""
        topic = self._thread_topic()
        if topic:
            return f"{topic} {question}"
        return self.llm.condense_query(self._thread_context(), question)

    def _collect_evidence(
        self, question: str, new_topic: bool, timings: dict
    ) -> tuple[Pack | None, list, list[str], list[str]]:
        """Search, fetch and compress. Returns (pack, results, queries, rag_terms)."""
        queries: list[str] = []
        wrote_queries = False
        if self.rephrase == "always" or (
            self.rephrase == "auto" and looks_conversational(question)
        ):
            queries = self._write_queries(question, timings)
            wrote_queries = True

        query = question
        if self.thread_on and not new_topic and self.thread:
            query = self._condense_query(question)
        t = time.perf_counter()
        results = search(query, max_results=self.max_sources)
        timings["search"] = time.perf_counter() - t

        pack: Pack | None = None
        docs: list = []
        rag_terms: list[str] = []
        if results:
            progress.status(f"Found {len(results)} results")
            t = time.perf_counter()
            docs = self.fetcher.fetch_all(results)
            timings["fetch"] = time.perf_counter() - t
            if docs:
                self.last_docs = docs

            t = time.perf_counter()
            if self.rag:
                rag_terms = self.llm.generate_query_terms(question)
                pack = compress(
                    question,
                    docs,
                    max_tokens=self.max_evidence_tokens,
                    query_terms=rag_terms,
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
            for group_query in queries[: self.max_extra_queries]:
                progress.status(f"Searching: {group_query}")
                groups.append(
                    search(group_query, max_results=3, backends=EXTRA_BACKENDS)
                )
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
                    rag_terms = terms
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

        return pack, results, queries, rag_terms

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

        new_topic = self.thread_on and self._looks_like_new_topic(question)
        reused = False
        reuse_pack: Pack | None = None
        if self.thread_on and not new_topic and self.last_docs:
            # RAG over the sources we already have, before going back to the web.
            t = time.perf_counter()
            trial = compress(question, self.last_docs, max_tokens=self.max_evidence_tokens)
            timings["reuse_check"] = time.perf_counter() - t
            if trial and _followup_coverage(question, trial.text) >= 0.6:
                reuse_pack = trial

        if reuse_pack is not None:
            pack = reuse_pack
            results = []
            queries = []
            rag_terms = []
            reused = True
            progress.status("Reusing the sources from the previous answer")
        else:
            pack, results, queries, rag_terms = self._collect_evidence(
                question, new_topic, timings
            )

        if not pack:
            reason = "no_results" if not results else "no_evidence"
            return Answer(
                REFUSAL, [], True, timings, reason=reason, queries=queries,
                rag_terms=rag_terms, reused=reused,
            )

        t = time.perf_counter()
        parts = split_questions(question)
        # Resolve anaphoric follow-ups ("its", "that", "what about...") into a
        # standalone question. Feeding the conversation into the answer prompt
        # confuses this small model into refusing, so resolve it first instead.
        answer_question = question
        if (
            self.thread_on
            and not new_topic
            and self.thread
            and (_ANAPHORA.search(question) or _FOLLOW_OPENER.search(question))
        ):
            t_resolve = time.perf_counter()
            answer_question = self.llm.resolve_question(
                self._thread_context(), question
            )
            timings["resolve"] = time.perf_counter() - t_resolve
        user_content = f"EVIDENCE\n{pack.text}\n\nQUESTION: {answer_question}"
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
                reused=reused,
            )

        return Answer(
            text, pack.sources, False, timings, pack.text, queries=queries,
            rag_terms=rag_terms, reused=reused,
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
