from __future__ import annotations

import hashlib
import pathlib
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import httpx
import trafilatura

from . import progress
from .search import SearchResult

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
SKIP_SUFFIXES = (
    ".pdf", ".zip", ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp",
    ".ico", ".mp4", ".mp3", ".gz", ".tar", ".dmg", ".exe",
)


@dataclass
class Document:
    url: str
    title: str
    domain: str
    text: str
    snippet: str = ""


class Fetcher:
    """Downloads pages concurrently and extracts their main text."""

    def __init__(
        self,
        cache_dir: str | pathlib.Path = ".cache/pages",
        timeout: float = 10.0,
        max_bytes: int = 2_000_000,
        workers: int = 5,
    ) -> None:
        self.cache_dir = pathlib.Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self.workers = workers
        self.client = httpx.Client(
            headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"},
            follow_redirects=True,
            timeout=timeout,
        )

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> "Fetcher":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _cache_path(self, url: str) -> pathlib.Path:
        digest = hashlib.sha1(url.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.txt"

    def fetch_text(self, url: str) -> str:
        if url.lower().endswith(SKIP_SUFFIXES):
            return ""

        cached = self._cache_path(url)
        if cached.exists():
            return cached.read_text(encoding="utf-8", errors="ignore")

        try:
            response = self.client.get(url)
        except Exception:
            return ""
        if response.status_code != 200:
            return ""

        ctype = response.headers.get("content-type", "").lower()
        if ctype and "html" not in ctype and "text" not in ctype:
            return ""

        html = response.text[: self.max_bytes]
        try:
            text = trafilatura.extract(
                html,
                include_comments=False,
                include_tables=False,
                favor_recall=True,
            ) or ""
        except Exception:
            return ""

        text = " ".join(text.split())
        if len(text) >= 200:
            try:
                cached.write_text(text, encoding="utf-8")
            except OSError:
                pass
        return text

    def fetch_all(self, results: list[SearchResult]) -> list[Document]:
        if not results:
            return []

        total = len(results)
        counter = {"done": 0}
        lock = threading.Lock()
        noun = "page" if total == 1 else "pages"
        progress.status(f"Reading {total} {noun}")

        def work(result: SearchResult) -> str:
            text = self.fetch_text(result.url)
            with lock:
                counter["done"] += 1
                if progress.is_tty():
                    progress.status(
                        f"Reading pages… {counter['done']}/{total}"
                    )
            return text

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            texts = list(pool.map(work, results))

        docs = []
        for result, text in zip(results, texts):
            if len(text) >= 200:
                docs.append(
                    Document(
                        url=result.url,
                        title=result.title,
                        domain=result.domain,
                        text=text,
                        snippet=result.snippet,
                    )
                )
        if len(docs) < total:
            progress.status(f"Read {len(docs)} of {total} {noun}")
        return docs
