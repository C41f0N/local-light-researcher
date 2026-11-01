"""Friendly in-place progress for a slow local model.

On a terminal the status is a small seven-row block: the bonfire on the left
and the current stage on the right. The fire ignites while the model loads,
burns full once it is warm, and acts as the spinner for later stages. When
stderr is not a terminal (piping, CI, ``--json``) it degrades to one plain line
per stage, exactly as before.
"""
from __future__ import annotations

import atexit
import shutil
import sys
import threading
import time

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
_lock = threading.RLock()
_message = ""
_key = ""
_stage_key = ""
_stage_at = 0.0
_frame = 0
_rendered = False
_block_rows = 0
_cursor_hidden = False
_thread: threading.Thread | None = None
_stop = threading.Event()
_tty = sys.stderr.isatty()

_fire: Fire | None = None
_fire_mode: str | None = None  # "ignite", "full", or None when cold
_streaming: bool = False  # when True, tokens are streaming; fire redraws in place
_stream_lines: int = 0  # newlines printed by the streamer so far
_hide_timer: bool = False  # when True, the timer line is blanked (no stuck 0.0s)
_fire_allowed: bool = True  # when False, status() renders a plain spinner (no fire)
_fire_heat = 0.0
_fire_started = 0.0
_burn_from = 0.0
_warm = False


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


def note_stream(text: str) -> None:
    """Track newlines printed by the streamer for cursor math."""
    global _stream_lines
    with _lock:
        _stream_lines += text.count("\n")


def _width() -> int:
    return max(shutil.get_terminal_size((80, 24)).columns - 2, 20)


def _use_fire() -> bool:
    """The block needs the fire, a message, a TTY and room for text."""
    return bool(
        _enabled
        and _tty
        and _fire_on
        and _fire_allowed
        and _message
        and _fire_mode is not None
        and _fire is not None
        and _width() >= 30
    )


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


def _render_block_locked() -> None:
    global _block_rows, _rendered, _cursor_hidden
    rows = _FIRE_ROWS
    colour = supports_color()
    body = _fire.rows() if colour else _fire.mono_rows()  # type: ignore[union-attr]
    if len(body) < rows:
        body = body + [""] * (rows - len(body))

    width = _width()
    available = max(width - _FIRE_COLS - 3, 8)
    # Status text sits at the bottom of the block, beside the fire's base,
    # instead of vertically centred.
    msg_row = rows - 1
    timer_row = rows - 2
    lines: list[str] = []
    for i in range(rows):
        text = ""
        if i == msg_row:
            text = _message
        elif i == timer_row and _stage_at and _fire_heat > 0.02 and not _hide_timer:
            text = f"{time.perf_counter() - _stage_at:.1f}s"
        if text:
            if len(text) > available:
                text = text[: available - 1] + "…"
            if colour:
                if i == msg_row:
                    text = f"\x1b[1m{text}\x1b[0m"
                else:
                    text = f"\x1b[38;5;244m{text}\x1b[0m"
            lines.append(f"{body[i]}  {text}")
        else:
            lines.append(body[i])

    if _block_rows != rows:
        # Reserve the block once, then keep the cursor on its first line.
        if not _cursor_hidden:
            sys.stderr.write("\x1b[?25l")
            _cursor_hidden = True
        sys.stderr.write("\n" * (rows - 1))
        sys.stderr.write(f"\x1b[{rows - 1}A")
        _block_rows = rows

    for i, line in enumerate(lines):
        sys.stderr.write("\r\x1b[2K" + line)
        if i < rows - 1:
            sys.stderr.write("\n")
    sys.stderr.write(f"\r\x1b[{rows - 1}A")
    sys.stderr.flush()
    _rendered = True


def _erase_block_locked() -> None:
    global _block_rows, _cursor_hidden
    if not _block_rows:
        return
    for i in range(_block_rows):
        sys.stderr.write("\r\x1b[2K")
        if i < _block_rows - 1:
            sys.stderr.write("\n")
    sys.stderr.write(f"\r\x1b[{_block_rows - 1}A")
    _block_rows = 0
    if _cursor_hidden:
        sys.stderr.write("\x1b[?25h")
        _cursor_hidden = False


def _render_locked() -> None:
    global _rendered
    if not (_enabled and _tty):
        return
    if _use_fire():
        _render_block_locked()
        return
    if not _message:
        return
    if _block_rows:
        _erase_block_locked()
    line = f"{_FRAMES[_frame % len(_FRAMES)]} {_message}"
    sys.stderr.write(f"\r\x1b[2K{line[: _width()]}")
    sys.stderr.flush()
    _rendered = True


def _animate() -> None:
    global _frame, _fire_heat
    while not _stop.wait(_FIRE_TICK if _fire_mode else _TICK):
        with _lock:
            if _streaming:
                # Keep the fire alive while tokens stream: redraw only the
                # fire block in place (save/restore cursor) so it doesn't
                # clobber the streamed text below it.
                if (
                    _rendered
                    and _block_rows
                    and _fire_mode is not None
                    and _fire is not None
                    and _message
                    and (_stream_lines + _block_rows)
                    <= shutil.get_terminal_size((80, 24)).lines
                ):
                    sys.stderr.write("\x1b7")  # save cursor
                    if _stream_lines + _block_rows > 0:
                        sys.stderr.write(f"\x1b[{_stream_lines + _block_rows}A")
                    _frame += 1
                    _fire_heat = _heat_now(time.perf_counter())
                    _fire.step(_fire_heat)
                    _render_locked()
                    sys.stderr.write("\x1b8")  # restore cursor
                    sys.stderr.flush()
                continue
            if _fire_mode is not None and _fire is not None and _message:
                _frame += 1
                _fire_heat = _heat_now(time.perf_counter())
                _fire.step(_fire_heat)
                _render_locked()
            elif _message:
                _frame += 1
                _render_locked()


def _ensure_thread() -> None:
    global _thread
    if _thread is None and _enabled and _tty:
        _thread = threading.Thread(target=_animate, name="progress", daemon=True)
        _thread.start()


def status(message: str) -> None:
    """Show a status phrase, growing the fire once the model is warm."""
    global _message, _key, _stage_key, _stage_at, _fire_mode, _fire_started, _burn_from
    if not _enabled:
        return
    _ensure_thread()
    key = message.split("…")[0].strip()
    now = time.perf_counter()
    with _lock:
        _message = message
        if not _tty:
            if key != _key:
                _key = key
                print(key, file=sys.stderr, flush=True)
            return
        if key != _stage_key:
            _stage_key = key
            _stage_at = now
        # After warmup every stage gets the full fire; between stages it is
        # hidden by clear() and comes straight back here.
        if _warm and _fire_on and _fire_mode is None:
            _fire_mode = "full"
            _fire_started = now
            _burn_from = _fire_heat
        _render_locked()


def ignite() -> None:
    """Start the slow fire-up that runs while the model is being built."""
    global _fire, _fire_mode, _fire_started, _fire_heat, _warm, _fire_allowed
    _fire_allowed = True
    if not (_enabled and _tty and _fire_on):
        return
    with _lock:
        _warm = False
        _fire = Fire()
        _fire_heat = 0.0
        _fire_mode = "ignite"
        _fire_started = time.perf_counter()
        _ensure_thread()


def burn() -> None:
    """The model is warm: grow the fire to full and keep it there."""
    global _fire, _fire_mode, _fire_started, _burn_from, _warm, _fire_allowed
    _warm = True
    _fire_allowed = True
    if not (_enabled and _tty and _fire_on):
        return
    with _lock:
        if _fire is None:
            _fire = Fire()
        _fire_mode = "full"
        _fire_started = time.perf_counter()
        _burn_from = _fire_heat


def start_streaming() -> None:
    """Begin streaming: keep the fire animating in place while tokens print below."""
    global _streaming, _stream_lines, _hide_timer
    with _lock:
        _hide_timer = True
        _stream_lines = 0
        # Redraw once without the timer so it doesn't show a stuck 0.0s.
        if _rendered and _tty and _block_rows:
            _render_locked()
        # Leave the cursor just below the block so tokens print underneath.
        if _rendered and _tty and _block_rows:
            sys.stderr.write(f"\x1b[{_block_rows}B\r")
            sys.stderr.flush()
        _streaming = True


def stop_streaming() -> None:
    """End streaming: resume normal fire behaviour."""
    global _streaming, _hide_timer
    with _lock:
        _streaming = False
        _hide_timer = False


def cool() -> None:
    """Hide the fire and forget the heat (idle, exit, ``--no-fire``)."""
    global _fire, _fire_mode, _fire_heat, _warm
    with _lock:
        _fire_mode = None
        _fire = None
        _fire_heat = 0.0
        _warm = False
        clear()


def clear() -> None:
    """Erase the status block."""
    global _message, _key, _stage_key, _rendered, _fire_mode
    with _lock:
        _message = ""
        _key = ""
        _stage_key = ""
        # Keep the heat: the next stage reappears at full burn instantly.
        _fire_mode = None
        if _rendered and _tty:
            if _block_rows:
                _erase_block_locked()
            else:
                sys.stderr.write("\r\x1b[2K")
            sys.stderr.flush()
        _rendered = False


def done(message: str = "") -> None:
    """Clear the status block, then optionally leave one quiet summary line."""
    clear()
    if _enabled and message:
        print(message, file=sys.stderr, flush=True)


def demo_fire(seconds: float = 11.0) -> None:
    """Run the ignition animation without loading a model."""
    global _fire, _fire_mode, _fire_started, _fire_heat, _burn_from
    global _message, _stage_key, _stage_at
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
        _fire = Fire()
        _fire_heat = 0.0
        _fire_mode = "ignite"
        _fire_started = time.perf_counter()
        _message = "Warming up (demo)"
        _stage_key = _message
        _stage_at = _fire_started
        _render_locked()
    try:
        time.sleep(min(8.0, seconds))
        with _lock:
            _fire_mode = "full"
            _fire_started = time.perf_counter()
            _burn_from = _fire_heat
            _message = "Ready"
            _stage_key = "Ready"
            _stage_at = time.perf_counter()
            _render_locked()
        time.sleep(max(0.0, seconds - 8.0))
    except KeyboardInterrupt:
        pass
    finally:
        cool()


atexit.register(clear)
