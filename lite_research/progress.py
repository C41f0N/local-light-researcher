"""Friendly in-place progress for a slow local model.

On a terminal this is a single animated status line that updates in place, so
the user sees motion and a short phrase ("Searching the web", "Thinking… 24
tokens") instead of a wall of timestamped log lines. When stderr is not a
terminal (piping, CI, ``--json``) it degrades to one plain line per stage.
"""
from __future__ import annotations

import atexit
import shutil
import sys
import threading

_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_TICK = 0.12

_enabled = True
_lock = threading.RLock()
_message = ""
_key = ""
_frame = 0
_rendered = False
_thread: threading.Thread | None = None
_stop = threading.Event()
_tty = sys.stderr.isatty()


def set_enabled(value: bool) -> None:
    global _enabled
    _enabled = value
    if not value:
        clear()


def is_enabled() -> bool:
    return _enabled


def is_tty() -> bool:
    """True when the status line can be redrawn in place."""
    return _enabled and _tty


def _width() -> int:
    return max(shutil.get_terminal_size((80, 24)).columns - 2, 20)


def _render_locked() -> None:
    global _rendered
    if not (_enabled and _tty and _message):
        return
    line = f"{_FRAMES[_frame % len(_FRAMES)]} {_message}"
    sys.stderr.write(f"\r\x1b[2K{line[: _width()]}")
    sys.stderr.flush()
    _rendered = True


def _animate() -> None:
    global _frame
    while not _stop.wait(_TICK):
        with _lock:
            if not _message:
                continue
            _frame += 1
            _render_locked()


def _ensure_thread() -> None:
    global _thread
    if _thread is None and _enabled and _tty:
        _thread = threading.Thread(target=_animate, name="progress", daemon=True)
        _thread.start()


def status(message: str) -> None:
    """Show a status phrase, updating the line in place on a terminal."""
    global _message, _key
    if not _enabled:
        return
    _ensure_thread()
    with _lock:
        key = message.split("…")[0].strip()
        if not _tty:
            if key != _key:
                _key = key
                print(key, file=sys.stderr, flush=True)
            return
        _message = message
        _render_locked()


def clear() -> None:
    """Erase the status line."""
    global _message, _key, _rendered
    with _lock:
        _message = ""
        _key = ""
        if _rendered and _tty:
            sys.stderr.write("\r\x1b[2K")
            sys.stderr.flush()
            _rendered = False


def done(message: str = "") -> None:
    """Clear the status line, then optionally leave one quiet summary line."""
    clear()
    if _enabled and message:
        print(message, file=sys.stderr, flush=True)


atexit.register(clear)
