from __future__ import annotations

import time
from dataclasses import dataclass
from urllib.parse import urlparse

from ddgs import DDGS

from . import progress

# "auto" aggregates several engines and is by far the most reliable from a
# residential IP. The named backends are fallbacks for when it gets throttled.
DEFAULT_BACKENDS = ("auto", "duckduckgo", "mojeek", "brave", "startpage")


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str

    @property
    def domain(self) -> str:
        return urlparse(self.url).netloc.removeprefix("www.")


def search(
    query: str,
    max_results: int = 6,
    backends: tuple[str, ...] = DEFAULT_BACKENDS,
    timeout: int = 8,
) -> list[SearchResult]:
    """Return up to max_results web results, trying backends in order."""
    # ddgs intermittently returns nothing for a query that works seconds later,
    # so give each backend a second chance before giving up.
    for attempt in range(2):
        for backend in backends:
            label = f"searching {backend}" + (" (retry)" if attempt else "")
            progress.log(label)
            try:
                raw = DDGS(timeout=timeout).text(
                    query, max_results=max_results * 2, backend=backend
                )
            except Exception:
                progress.log(f"  {backend}: no response")
                continue

            results: list[SearchResult] = []
            per_domain: dict[str, int] = {}
            for item in raw or []:
                url = item.get("href") or item.get("url") or ""
                if not url.startswith("http"):
                    continue
                domain = urlparse(url).netloc.removeprefix("www.")
                # Two results per domain is plenty and keeps the evidence diverse.
                if per_domain.get(domain, 0) >= 2:
                    continue
                per_domain[domain] = per_domain.get(domain, 0) + 1
                results.append(
                    SearchResult(
                        title=(item.get("title") or domain).strip(),
                        url=url,
                        snippet=(item.get("body") or "").strip(),
                    )
                )
                if len(results) >= max_results:
                    break

            if results:
                progress.log(f"  {backend}: {len(results)} results")
                return results
            progress.log(f"  {backend}: no results")
        if attempt == 0:
            time.sleep(0.8)

    return []
