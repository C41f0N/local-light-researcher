"""Deterministic evidence compression: no model, just BM25 + heuristics.

This is what makes a 1.5B model viable: ~25k tokens of scraped text become
~900 tokens of ranked, de-duplicated evidence.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from . import progress
from .fetch import Document

_WORD = re.compile(r"[a-z0-9]+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
_URL = re.compile(r"https?://|\bwww\.", re.IGNORECASE)

_STOP = set(
    """a an and are as at be been but by can could did do does for from had has
    have how i if in into is it its may might more most not of on or our should
    than that the their them then there these they this to was we were what when
    where which who why will with would you your""".split()
)

# Boilerplate that trafilatura keeps but that never answers anything.
_JUNK = (
    re.compile(r"\bRetrieved\b[^.]*\b(19|20)\d{2}\b", re.IGNORECASE),
    re.compile(r"\bsigned (in|out)\b[^.]*another (tab|window)\b", re.IGNORECASE),
    re.compile(r"\bRefresh the page\b|\breload to refresh\b", re.IGNORECASE),
    re.compile(r"\bswitch to mobile version\b|\bAll rights reserved\b|\bCopyright \(c\)", re.IGNORECASE),
    re.compile(r"\bPrivacy Policy\b|\bTerms of Service\b|\bCookie Policy\b", re.IGNORECASE),
    re.compile(r"\bJump to (content|navigation|search)\b", re.IGNORECASE),
    re.compile(r"[\u2191\u2193]"),  # Wikipedia citation-backlink arrows
)
_LEAD_QUOTES = "\"'“”‘’"

# Relative weights for the non-lexical signals, expressed as a fraction of the
# best BM25 score so they behave the same on large and tiny corpora.
TITLE_WEIGHT = 0.30
LEAD_WEIGHTS = (0.35, 0.15)  # first and second sentence of a document

# Question words that rarely appear verbatim in the sentence that answers them
# ("spouse: Noor-us-Sabah" vs "his wife's name"). Expanded before BM25.
_EXPAND = {
    "wife": ("spouse", "married", "marriage", "husband", "partner", "wedding"),
    "husband": ("spouse", "married", "marriage", "wife", "partner", "wedding"),
    "spouse": ("wife", "husband", "married", "marriage", "partner"),
    "married": ("marriage", "wedding", "wife", "husband", "spouse"),
    "marriage": ("wedding", "wife", "husband", "spouse"),
    "name": ("named", "called"),
    "born": ("birth", "birthday"),
    "died": ("death", "dead"),
    "age": ("born", "birth", "old"),
}

# How much raw page text each Source retains for the interactive reader. Five
# answers of five sources at this cap is a few MB worst case, usually far less.
KEPT_PAGE_CHARS = 120_000


def tokenize(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if len(w) > 1 and w not in _STOP]


def _expand(tokens: list[str]) -> list[str]:
    """Add synonyms for question words, keeping first-seen order."""
    expanded = list(tokens)
    for token in tokens:
        expanded.extend(_EXPAND.get(token, ()))
    return list(dict.fromkeys(expanded))


def _split_long(text: str, max_len: int) -> list[str]:
    """Break an over-long 'sentence' at clause boundaries instead of dropping it."""
    pieces = re.split(r"(?<=[;,])\s+", text)
    out: list[str] = []
    buf = ""
    for piece in pieces:
        if not buf:
            buf = piece
        elif len(buf) + 1 + len(piece) <= max_len:
            buf += " " + piece
        else:
            out.append(buf)
            buf = piece
    if buf:
        out.append(buf)

    final: list[str] = []
    for piece in out:
        while len(piece) > max_len:
            cut = piece.rfind(" ", 0, max_len)
            if cut <= 0:
                cut = max_len
            final.append(piece[:cut])
            piece = piece[cut:].lstrip()
        if piece:
            final.append(piece)
    return final


def split_sentences(text: str, max_len: int = 480, min_len: int = 40) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    out: list[str] = []
    for chunk in (c.strip() for c in _SENTENCE.split(text)):
        if not chunk:
            continue
        if len(chunk) <= max_len:
            out.append(chunk)
        else:
            out.extend(_split_long(chunk, max_len))

    out = [p for p in out if len(p) >= min_len]
    if out:
        return out
    # Fallback for pages without normal sentence casing/punctuation.
    return [text[i : i + 300] for i in range(0, len(text), 300) if len(text[i : i + 300]) >= min_len]


def _is_junk(sentence: str) -> bool:
    if any(pattern.search(sentence) for pattern in _JUNK):
        return True
    if _URL.search(sentence):
        return True
    # Citation fragments and article titles almost always start with a quote.
    if sentence[0] in _LEAD_QUOTES:
        return True
    # Bare domain names ("asialink.unimelb.edu.au.") are reference leftovers.
    if " " not in sentence.strip():
        return True
    digits = sum(ch.isdigit() for ch in sentence)
    # Only reject short, digit-heavy fragments (citation lines, counters).
    # A normal sentence with a date, price or population must survive: at the
    # old 0.12 threshold "born on 5 October 1952" was thrown away as junk.
    if len(sentence) < 100 and digits / max(len(sentence), 1) > 0.28:
        return True
    return False


def _bm25(query: list[str], docs: list[list[str]], k1: float = 1.5, b: float = 0.75) -> list[float]:
    n = len(docs)
    avgdl = sum(len(d) for d in docs) / max(n, 1)
    df: dict[str, int] = {}
    for doc in docs:
        for term in set(doc):
            df[term] = df.get(term, 0) + 1

    scores = []
    for doc in docs:
        tf: dict[str, int] = {}
        for term in doc:
            tf[term] = tf.get(term, 0) + 1
        score = 0.0
        for q in query:
            if q not in tf:
                continue
            idf = math.log(1 + (n - df[q] + 0.5) / (df[q] + 0.5))
            score += idf * (tf[q] * (k1 + 1)) / (
                tf[q] + k1 * (1 - b + b * len(doc) / max(avgdl, 1))
            )
        scores.append(score)
    return scores


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass
class Source:
    n: int
    title: str
    url: str
    domain: str
    # Kept so the REPL can show the page the answer came from. The reader caps
    # it; evidence selection never touches this field.
    text: str = ""
    used: list[str] = field(default_factory=list)


@dataclass
class Pack:
    text: str
    sources: list[Source]
    score: float = 0.0

    def __bool__(self) -> bool:
        return bool(self.text and self.sources)


def compress(
    question: str,
    docs: list[Document],
    max_tokens: int = 900,
    max_per_doc: int = 3,
    max_sentences_per_doc: int = 800,
    query_terms: list[str] | None = None,
) -> Pack | None:
    if query_terms:
        # RAG path: model-generated retrieval terms, normalised the same way as
        # document text (lowercase, stop words removed) so BM25 can match them.
        query = _expand(tokenize(" ".join(query_terms)))
    else:
        query = _expand(tokenize(question))
    if not query or not docs:
        return None

    progress.status("Picking out the relevant parts")

    candidates: list[tuple[int, int, str, list[str], float]] = []
    doc_title_hit: dict[int, float] = {}
    for di, doc in enumerate(docs):
        # The entity name often only appears in the title, never in the body
        # (GitHub profiles, personal sites). Reward documents whose title or
        # search snippet matches the question.
        headline = set(tokenize(f"{doc.title} {doc.snippet}"))
        title_hit = len(set(query) & headline) / len(query)
        doc_title_hit[di] = title_hit

        for si, sentence in enumerate(split_sentences(doc.text)[:max_sentences_per_doc]):
            if _is_junk(sentence):
                continue
            # FAQ pages repeat the question as a heading; the answer is in the
            # next sentence, so a question sentence is never good evidence.
            if sentence.rstrip().endswith("?"):
                continue
            toks = tokenize(sentence)
            if len(toks) < 4:
                continue
            candidates.append((di, si, sentence, toks, title_hit))

    if not candidates:
        return None

    bm25 = _bm25(query, [c[3] for c in candidates])
    peak = max(bm25)
    # With no lexical overlap at all (username only in the title), fall back to
    # a unit scale so the title signal can still select evidence.
    scale = peak if peak > 0 else 1.0

    # Drop documents with no signal at all: neither the body nor the title
    # mentions anything from the question. They only add hallucination surface.
    doc_best: dict[int, float] = {}
    for raw, candidate in zip(bm25, candidates):
        di = candidate[0]
        doc_best[di] = max(doc_best.get(di, 0.0), raw)
    relevant = {di for di, best in doc_best.items() if best > 0 or doc_title_hit.get(di, 0) > 0}

    scores: list[float] = []
    for raw, (di, si, _sentence, _toks, title_hit) in zip(bm25, candidates):
        if di not in relevant:
            scores.append(0.0)
            continue
        lead = LEAD_WEIGHTS[si] if si < len(LEAD_WEIGHTS) else 0.0
        scores.append(raw + scale * (TITLE_WEIGHT * title_hit + lead))

    order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)

    chosen: list[int] = []
    chosen_sets: list[set[str]] = []
    per_doc: dict[int, int] = {}
    budget_chars = max_tokens * 4  # ~4 chars/token is a safe English estimate
    used = 0

    for i in order:
        if scores[i] <= 0:
            break
        di, _si, sentence, toks, title_hit = candidates[i]
        # Title and lead bonuses should rank real matches, not invent them:
        # a sentence with no lexical match is kept only when the page title is
        # the entity itself (profile pages whose body never repeats the name).
        if bm25[i] <= 0 and title_hit < 0.99:
            continue
        if per_doc.get(di, 0) >= max_per_doc:
            continue
        tset = set(toks)
        if any(_jaccard(tset, s) > 0.6 for s in chosen_sets):
            continue
        if used + len(sentence) > budget_chars:
            continue
        chosen.append(i)
        chosen_sets.append(tset)
        per_doc[di] = per_doc.get(di, 0) + 1
        used += len(sentence)
        if used >= budget_chars * 0.95:
            break

    # One strong sentence is a valid answer to "who is X"; do not discard it.
    if not chosen:
        return None

    grouped: dict[int, list[tuple[int, str]]] = {}
    for i in chosen:
        di, si, sentence, _ = candidates[i][:4]
        grouped.setdefault(di, []).append((si, sentence))

    sources: list[Source] = []
    lines: list[str] = []
    for n, di in enumerate(sorted(grouped), start=1):
        doc = docs[di]
        picked = [s for _, s in sorted(grouped[di], key=lambda x: x[0])]
        body = " ".join(picked)
        # Include the page title: for profile pages it *is* the definition.
        lines.append(f"[{n}] {doc.title} ({doc.domain}) {body}")
        sources.append(
            Source(
                n=n,
                title=doc.title,
                url=doc.url,
                domain=doc.domain,
                text=doc.text[:KEPT_PAGE_CHARS],
                used=picked,
            )
        )

    text = "\n".join(lines)
    progress.status(f"Found {len(grouped)} promising pages")
    return Pack(text, sources, score=max(scores))
