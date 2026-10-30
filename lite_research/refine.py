"""Decide when a question needs extra searches, and turn model output into them.

Deliberately model-free: these are heuristics and parsing, so the expensive
decision to call the model can be tested on its own.
"""
from __future__ import annotations

import re

from .compress import tokenize
from .search import SearchResult

# Openers that signal a conversational question rather than a search query.
_CHATTY = re.compile(
    r"\b(?:tell me|explain(?: to me)?|i (?:want|need|would like) to know|"
    r"can you|could you|do you know|what do you know|help me|"
    r"i was wondering|i'm curious|please)\b",
    re.IGNORECASE,
)
_MULTI = re.compile(r"\b(?:and|as well as|versus|vs\.?|or)\b", re.IGNORECASE)
_COMPARE = re.compile(r"\b(?:compare|comparison|difference between)\b", re.IGNORECASE)
_QUERY_PREFIX = re.compile(r"^\s*(?:query|search|q)\s*[:\-]\s*", re.IGNORECASE)
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")
_ECHO = re.compile(r"^\s*(?:here (?:are|is)|sure|certainly)\b", re.IGNORECASE)
_SENTENCE_PUNCT = re.compile(r"[.!?;:]$")
_CLAUSE_SPLIT = re.compile(r"\s+(?:and|or|versus|vs\.?|compared to)\s+", re.IGNORECASE)
_QUESTION_START = re.compile(
    r"^(?:what|who|when|where|why|how|which|is|are|was|were|does|did|can)\b",
    re.IGNORECASE,
)

# Words that survive tokenize() but make useless keywords when the model has
# nothing to offer.
_NOISE = {
    "he", "she", "him", "her", "his", "they", "guy", "girl", "thing", "things",
    "person", "people", "someone", "somebody", "stuff", "actually", "basically",
}


def looks_conversational(question: str) -> bool:
    """True when the wording is chatty enough that a raw search will struggle."""
    words = question.split()
    if _CHATTY.search(question):
        return True
    if len(words) > 12:
        return True
    if question.count("?") > 1:
        return True
    if _COMPARE.search(question):
        return True
    return len(words) >= 8 and bool(_MULTI.search(question))


def split_questions(question: str, limit: int = 3) -> list[str]:
    """Break a multi-part question into parts, or return [] for a single one.

    Only splits where the shape is clear: separate question marks, or an "and"
    with at least three words on each side. "black and white" stays intact.
    """
    parts: list[str] = []
    for chunk in re.split(r"\?(?:\s+|$)", question):
        chunk = chunk.strip(" .!;,")
        if not chunk:
            continue
        if len(chunk.split()) > 6:
            halves = re.split(
                r"\s+and\s+", chunk, maxsplit=1, flags=re.IGNORECASE
            )
            if len(halves) == 2 and all(len(h.split()) >= 3 for h in halves):
                parts.extend(h.strip(" .!;,") for h in halves)
                continue
        parts.append(chunk)

    unique: list[str] = []
    seen: set[str] = set()
    for part in parts:
        key = part.lower()
        if key not in seen:
            seen.add(key)
            unique.append(part)
    if len(unique) < 2:
        return []
    return unique[:limit]


def coverage(question: str, evidence: str) -> float:
    """How much of the question's wording the evidence actually covers.

    Weighted by word length: matching "2026" should not hide a missing
    "flurblesnark", while short glue words barely matter.
    """
    asked = set(tokenize(question))
    if not asked:
        return 1.0
    found = set(tokenize(evidence))
    total = sum(len(word) for word in asked)
    hit = sum(len(word) for word in asked if word in found)
    return hit / total


def is_weak(
    question: str,
    results: list[SearchResult],
    docs: list,
    pack,
) -> bool:
    """Did the first attempt fail to produce usable, on-topic evidence?"""
    if not results or len(docs) < 2 or pack is None:
        return True
    return coverage(question, pack.text) < 0.6


def parse_queries(raw: str, original: str, limit: int = 3) -> list[str]:
    """Pull usable search queries out of whatever the model wrote."""
    queries: list[str] = []
    seen = {original.strip().lower()}
    for line in raw.splitlines():
        text = _BULLET.sub("", line).strip()
        text = _QUERY_PREFIX.sub("", text)
        text = text.strip(" \t\"'`“”‘’")
        text = _SENTENCE_PUNCT.sub("", text).strip()
        if not text or _ECHO.search(text):
            continue
        words = text.split()
        if not 2 <= len(words) <= 10:
            continue
        # A full question is what we were trying to escape; quotes belong to
        # the model's prose, not to a search.
        if _QUESTION_START.match(text) and len(words) > 4:
            continue
        if any(char in text for char in "\"“”"):
            continue
        if "not in sources" in text.lower():
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        queries.append(text)
        if len(queries) >= limit:
            break
    return queries


def fallback_queries(question: str, limit: int = 3) -> list[str]:
    """Cheap keyword queries for when the model returns nothing usable."""
    keywords = [w for w in tokenize(question) if w not in _NOISE]
    if not keywords:
        return []
    queries = [" ".join(keywords[:8])]
    for clause in _CLAUSE_SPLIT.split(question)[1:]:
        words = [w for w in tokenize(clause) if w not in _NOISE]
        if len(words) >= 2:
            queries.append(" ".join(words[:8]))
    unique: list[str] = []
    seen = set()
    for query in queries:
        key = query.lower()
        if key not in seen:
            seen.add(key)
            unique.append(query)
    return unique[:limit]


def merge_results(
    groups: list[list[SearchResult]], max_results: int, per_domain: int = 2
) -> list[SearchResult]:
    """Merge result lists in priority order, dropping duplicate URLs/domains."""
    merged: list[SearchResult] = []
    seen_urls: set[str] = set()
    per: dict[str, int] = {}
    for group in groups:
        for result in group:
            key = result.url.rstrip("/").lower()
            if key in seen_urls:
                continue
            if per.get(result.domain, 0) >= per_domain:
                continue
            per[result.domain] = per.get(result.domain, 0) + 1
            seen_urls.add(key)
            merged.append(result)
            if len(merged) >= max_results:
                return merged
    return merged
