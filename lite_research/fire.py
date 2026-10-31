"""The classic Doom/demoscene fire, rendered into a few terminal cells.

The simulation is Lode Vandevenne's version: the bottom row is refilled with
random fuel every frame, and each pixel above it becomes the average of the
three pixels below plus the one two rows down, so the flame cools as it rises.
A small rightward wind makes it lean. The palette is a hand-picked orange/red
ramp in xterm-256 colours; heat scales how much fuel is available, which is
what makes the fire grow from embers to a full burn.

One terminal cell shows two pixel rows: the background colour paints the upper
half and the foreground colour paints the glyph. The glyph is ``_``, the only
pure-ASCII character that sits at the bottom of a cell, so the cell reads as a
block of the upper pixel with a thin lower-pixel ember line.
"""
from __future__ import annotations

import os
import random
import sys
import time

# Black -> maroon -> red -> orange -> amber. Deliberately no white: the top of
# the ramp should read as hot amber, not a blown-out highlight.
PALETTE = (16, 52, 88, 124, 160, 196, 202, 208, 214)

GLYPH = "_"
_SOLID = " .:-=+*#%@"

# A cell paints the upper pixel across its whole area, so a low gamma makes the
# whole 4-row block glow instead of only the fuel row.
_GAMMA = 0.55

# Lode's divisor is a sum of four neighbours. 0.20 keeps ~80% of the heat per
# row: on an 8-pixel grid that is enough for the tips to reach the top at full
# heat, while a half-burnt fire stops around the third terminal row.
_COOLING = 0.20

# Fuel grows quadratically with heat, so the first few seconds of warmup are
# embers rather than an already-roaring fire.
_FUEL_EXPONENT = 2.0


def _color(value: int) -> int:
    """Map a 0-255 intensity to an xterm-256 index through the palette.

    The gamma lifts the dark end so a half-burnt fire still shows colour in
    all four rows, not just the fuel row.
    """
    if value <= 3:
        return PALETTE[0]
    index = int((value / 255) ** _GAMMA * (len(PALETTE) - 1))
    return PALETTE[min(index, len(PALETTE) - 1)]


def supports_color() -> bool:
    """True when this stderr can show xterm-256 colours."""
    if os.environ.get("NO_COLOR") is not None:
        return False
    if os.environ.get("TERM", "") in ("", "dumb"):
        return False
    return sys.stderr.isatty()


class Fire:
    """A width x height intensity grid, stepped one frame at a time."""

    def __init__(
        self,
        width: int = 6,
        height: int = 8,
        wind: float = 0.25,
        decay: int = 8,
        cooling: float = _COOLING,
    ) -> None:
        if width < 1 or height < 2:
            raise ValueError("fire needs width >= 1 and height >= 2")
        self.width = width
        self.height = height
        self.wind = wind
        self.decay = decay
        self.cooling = cooling
        self.grid = [[0] * width for _ in range(height)]

    def step(self, heat: float = 1.0) -> None:
        """Advance one frame. ``heat`` 0..1 controls fuel and flame height."""
        heat = max(0.0, min(1.0, heat))
        w, h = self.width, self.height
        fuel = int(255 * heat**_FUEL_EXPONENT)

        bottom = self.grid[h - 1]
        for x in range(w):
            # Keep a little variation in the fuel even at full heat so the
            # base flickers; at low heat the whole row is dim and sparse.
            low = fuel // 4
            bottom[x] = random.randint(low, fuel) if fuel else 0

        rnd = random.random
        randint = random.randint
        for y in range(h - 1):
            below = self.grid[y + 1]
            two = self.grid[y + 2] if y + 2 < h else self.grid[h - 1]
            row = self.grid[y]
            for x in range(w):
                # Wind samples one column to the right, which leans the whole
                # column without tearing the flame apart.
                shift = 1 if rnd() < self.wind else 0
                value = int(
                    (
                        below[(x - 1 + shift) % w]
                        + below[(x + shift) % w]
                        + below[(x + 1 + shift) % w]
                        + two[(x + shift) % w]
                    )
                    * self.cooling
                )
                value -= randint(0, self.decay)
                row[x] = value if value > 0 else 0

    # -- rendering -----------------------------------------------------------
    def rows(self, glyph: str = GLYPH) -> list[str]:
        """ANSI lines, two pixel rows per terminal row.

        Cold cells emit a plain space instead of a black background, so the
        fire stays invisible on light terminals until it actually burns.
        """
        out = []
        for y in range(0, self.height, 2):
            upper = self.grid[y]
            lower = self.grid[y + 1] if y + 1 < self.height else upper
            cells = []
            for x in range(self.width):
                up = _color(upper[x])
                low = _color(lower[x])
                if up == PALETTE[0] and low == PALETTE[0]:
                    cells.append(" ")
                    continue
                background = "\x1b[49m" if up == PALETTE[0] else f"\x1b[48;5;{up}m"
                # When the lower pixel is cold the glyph must vanish into the
                # upper colour, otherwise it draws a bright line that is not
                # part of the fire.
                foreground = f"\x1b[38;5;{up if low == PALETTE[0] else low}m"
                cells.append(background + foreground + glyph)
            out.append("".join(cells) + "\x1b[0m")
        return out

    def mono_rows(self) -> list[str]:
        """Four monochrome rows for ``NO_COLOR`` terminals and pipes."""
        out = []
        for y in range(0, self.height, 2):
            upper = self.grid[y]
            lower = self.grid[y + 1] if y + 1 < self.height else upper
            line = "".join(
                _SOLID[
                    min(
                        int(
                            (max(upper[x], lower[x]) / 255) ** _GAMMA
                            * (len(_SOLID) - 1)
                        ),
                        len(_SOLID) - 1,
                    )
                ]
                for x in range(self.width)
            )
            out.append(line)
        return out

    def ascii(self) -> list[str]:
        """One character per pixel row, for tests and piped snapshots."""
        return [
            "".join(
                _SOLID[min(v * len(_SOLID) // 256, len(_SOLID) - 1)] for v in row
            )
            for row in self.grid
        ]

    def bright_rows(self) -> int:
        """How many rows carry visible fire; used by tests."""
        return sum(1 for row in self.grid if max(row) > 8)


def demo(seconds: float = 10.0, glyph: str = GLYPH, snapshots: bool = False) -> None:
    """Run the fire without the model. Piped output prints still frames."""
    fire = Fire()
    started = time.perf_counter()
    if snapshots or not sys.stdout.isatty():
        for step in range(13):
            heat = step / 12
            for _ in range(6):
                fire.step(heat)
            print(f"heat {heat:.2f} rows={fire.bright_rows()}")
            for line in fire.ascii():
                print("  " + line)
            print()
        return

    # Reserve the block, then keep the cursor at its first line between
    # frames: write four lines (each ending in a newline) and move back up.
    rows = 4
    sys.stdout.write("\n" * (rows - 1))
    sys.stdout.flush()
    try:
        while True:
            elapsed = time.perf_counter() - started
            heat = min(1.0, elapsed / 8.0)
            fire.step(heat)
            body = "".join(f"\r\x1b[2K{line}\n" for line in fire.rows(glyph))
            sys.stdout.write(f"\x1b[{rows - 1}A{body}")
            sys.stdout.flush()
            if seconds and elapsed > seconds:
                break
            time.sleep(1 / 15)
    except KeyboardInterrupt:
        pass
    finally:
        for i in range(rows):
            sys.stdout.write("\r\x1b[2K" + ("\n" if i < rows - 1 else ""))
        sys.stdout.write(f"\r\x1b[{rows - 1}A")
        sys.stdout.flush()


if __name__ == "__main__":
    glyph = GLYPH
    snap = False
    for arg in sys.argv[1:]:
        if arg.startswith("--glyph="):
            glyph = arg.split("=", 1)[1]
        elif arg == "--snap":
            snap = True
    demo(glyph=glyph, snapshots=snap)
