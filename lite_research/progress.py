"""Live progress and the bonfire, rendered with rich on a TTY.

The fire sits in a narrow right-hand column and the stage message plus the
streamed answer flow in the left column, so the animation and the text never
fight over the same cells. When stderr is not a terminal (pipes, ``--json``,
``--quiet``, ``NO_COLOR``) it degrades to the old plain stage lines.
"""
from __future__ import annotations

import atexit
import sys
import threading
import time

from rich.console import Console
from rich.live import Live
from rich.table import Table
from rich.text import Text

from .fire import Fire, supports_color

_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
_TICK = 0.12
_FIRE_TICK = 1 / 15
_FIRE_ROWS = 4
_FIRE_COLS = 10
_IGNITE_SECONDS = 10.0
_IGNITE_CAP = 0.6
_BURN_SECONDS = 1.8

_enabled = True
_fire_on = True
_fire_allowed = True
_tty = sys.stderr.isatty()
_colour = supports_color()

_lock = threading.RLock()
_stage = ""
_answer = ""
_key = ""
_stage_at = 0.0
_frame = 0

_fire: Fire | None = None
_fire_mode: str | None = None  # "ignite", "full", or None when cold
_fire_heat = 0.0
_fire_started = 0.0
_burn_from = 0.0
_warm = False

_live: Live | None = None
_thread: threading.Thread | None = None
_stop = threading.Event()

_console = Console(stderr=True, highlight=False, soft_wrap=False)


def _use_view() -> bool:
    """True when the rich live view is appropriate."""
    return bool(_enabled and _tty and _fire_on)


# -- state -------------------------------------------------------------------
def set_enabled(value: bool) -> None:
    global _enabled
    _enabled = value
    if not value:
        cool()


def is_enabled() -> bool:
    return _enabled


def set_fire(value: bool) -> None:
    """Turn the fire on or off (``--no-fire``)."""
    global _fire_on
    _fire_on = value
    if not value:
        cool()


def set_fire_allowed(value: bool) -> None:
    """Show the fire (model runs) or a plain spinner (search/fetch/etc.)."""
    global _fire_allowed
    _fire_allowed = value


def is_tty() -> bool:
    """True when the status can be redrawn in place."""
    return _enabled and _tty


def is_view() -> bool:
    """True when the rich two-pane view is active (so streaming is visible)."""
    return _use_view()


# -- rendering ---------------------------------------------------------------
def _heat_now(now: float) -> float:
    if _fire_mode == "ignite":
        return min(
            _IGNITE_CAP,
            (now - _fire_started) / _IGNITE_SECONDS * _IGNITE_CAP,
        )
    if _fire_mode == "full":
        if _fire_heat >= 1.0:
            return 1.0
        grown = _burn_from + (now - _fire_started) / _BURN_SECONDS * (1.0 - _burn_from)
        return min(1.0, grown)
    return 0.0


def _fire_renderable() -> Text:
    if _fire is None:
        return Text("")
    lines = _fire.rows() if _colour else _fire.mono_rows()
    if _colour:
        return Text.from_ansi("\n".join(lines))
    return Text("\n".join(lines))


def _render():
    if not _stage and not _answer:
        return Text("")
    stage = _stage or "Working"
    if not (_fire_allowed and _fire_mode is not None and _fire is not None):
        return Text(f"{_FRAMES[_frame % len(_FRAMES)]} {stage}", style="bold")

    left = Text()
    left.append(stage, style="bold")
    if _answer:
        left.append("\n")
        left.append(_answer)

    # expand=True makes the left column soak up the spare width so the fire
    # sits flush against the right edge of the terminal.
    grid = Table.grid(expand=True, padding=(0, 2), pad_edge=False)
    grid.add_column(ratio=1, overflow="fold")
    grid.add_column(width=_FIRE_COLS)
    grid.add_row(left, _fire_renderable())
    return grid


def _ensure_live() -> None:
    global _live
    if not _use_view():
        return
    if _live is None:
        _live = Live(
            get_renderable=_render,
            console=_console,
            refresh_per_second=15,
            auto_refresh=False,
            transient=True,
        )
    if not _live.is_started:
        _live.start(refresh=True)
    _ensure_thread()


def _refresh() -> None:
    if _live is not None and _live.is_started:
        _live.refresh()


def _ensure_thread() -> None:
    global _thread
    if _thread is None and _use_view():
        _thread = threading.Thread(target=_animate, name="progress", daemon=True)
        _thread.start()


def _animate() -> None:
    global _frame, _fire_heat
    while not _stop.wait(_FIRE_TICK):
        with _lock:
            if _live is None or not _live.is_started:
                continue
            _frame += 1
            if _fire_mode is not None and _fire is not None and _stage:
                _fire_heat = _heat_now(time.perf_counter())
                _fire.step(_fire_heat)
            _refresh()


# -- public API --------------------------------------------------------------
def status(message: str) -> None:
    """Show a status phrase; the fire grows once the model is warm."""
    global _stage, _key, _stage_at, _fire_mode, _fire_started, _burn_from
    if not _enabled:
        return
    key = message.split("…")[0].strip()
    now = time.perf_counter()
    if not _use_view():
        if key != _key:
            _key = key
            print(key, file=sys.stderr, flush=True)
        return
    with _lock:
        _stage = message
        if key != _key:
            _key = key
            _stage_at = now
        if _warm and _fire_on and _fire_mode is None:
            _fire_mode = "full"
            _fire_started = now
            _burn_from = _fire_heat
        _ensure_live()
        _refresh()


def ignite() -> None:
    """Start the slow fire-up that runs while the model is being built."""
    global _fire, _fire_mode, _fire_started, _fire_heat, _warm, _fire_allowed
    _fire_allowed = True
    if not _use_view():
        return
    with _lock:
        _warm = False
        _fire = Fire()
        _fire_heat = 0.0
        _fire_mode = "ignite"
        _fire_started = time.perf_counter()
        _ensure_live()


def burn() -> None:
    """The model is warm: grow the fire to full and keep it there."""
    global _fire, _fire_mode, _fire_started, _burn_from, _warm, _fire_allowed
    _warm = True
    _fire_allowed = True
    if not _use_view():
        return
    with _lock:
        if _fire is None:
            _fire = Fire()
        _fire_mode = "full"
        _fire_started = time.perf_counter()
        _burn_from = _fire_heat
        _ensure_live()


def start_streaming() -> None:
    """Begin streaming: answer text fills the left pane under the stage line."""
    global _answer
    with _lock:
        _answer = ""
        _refresh()


def append_answer(text: str) -> None:
    """Append a streamed token chunk to the answer pane."""
    global _answer
    with _lock:
        _answer += text
        _refresh()


def stop_streaming() -> None:
    """End streaming; the final answer is printed normally by the caller."""
    _refresh()


def clear() -> None:
    """Erase the live view and reset the stage text."""
    global _stage, _answer, _key, _fire_mode, _live
    with _lock:
        _stage = ""
        _answer = ""
        _key = ""
        _fire_mode = None
        if _live is not None and _live.is_started:
            _live.stop()


def done(message: str = "") -> None:
    """Clear the view, then optionally leave one quiet summary line."""
    clear()
    if _enabled and message:
        print(message, file=sys.stderr, flush=True)


def cool() -> None:
    """Hide the fire and forget the heat (idle, exit, ``--no-fire``)."""
    global _fire, _fire_mode, _fire_heat, _warm, _stage, _answer
    with _lock:
        _fire_mode = None
        _fire = None
        _fire_heat = 0.0
        _warm = False
        _stage = ""
        _answer = ""
        if _live is not None and _live.is_started:
            _live.stop()


def demo_fire(seconds: float = 11.0) -> None:
    """Run the ignition animation without loading a model."""
    global _fire, _fire_mode, _fire_started, _fire_heat, _burn_from
    global _stage, _key, _stage_at, _warm, _fire
    set_fire(True)
    if not (_enabled and _tty):
        fire = Fire()
        for step in range(13):
            heat = step / 12
            for _ in range(6):
                fire.step(heat)
            print(f"heat {heat:.2f} rows={fire.bright_rows()}")
            for line in fire.mono_rows():
                print("  " + line)
            print()
        return

    _ensure_thread()
    with _lock:
        _warm = True
        _fire = Fire()
        _fire_heat = 0.0
        _fire_mode = "ignite"
        _fire_started = time.perf_counter()
        _stage = "Warming up (demo)"
        _key = _stage
        _stage_at = _fire_started
        _ensure_live()
    try:
        time.sleep(min(8.0, seconds))
        with _lock:
            _fire_mode = "full"
            _fire_started = time.perf_counter()
            _burn_from = _fire_heat
            _stage = "Ready"
            _key = "Ready"
            _stage_at = time.perf_counter()
            _refresh()
        time.sleep(max(0.0, seconds - 8.0))
    except KeyboardInterrupt:
        pass
    finally:
        cool()


atexit.register(clear)
