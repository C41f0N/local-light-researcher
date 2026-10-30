"""Tiny stderr progress reporter.

Deliberately dependency-free and lock-free: it is called from the fetch thread
pool as well as the main thread, and lines must appear immediately even while
the CPU is pinned by inference.
"""
from __future__ import annotations

import sys
import time

_enabled = True
_start = time.perf_counter()


def set_enabled(value: bool) -> None:
    global _enabled
    _enabled = value


def is_enabled() -> bool:
    return _enabled


def log(message: str) -> None:
    """Write one timestamped progress line to stderr."""
    if not _enabled:
        return
    elapsed = time.perf_counter() - _start
    print(f"[{elapsed:6.2f}s] {message}", file=sys.stderr, flush=True)
