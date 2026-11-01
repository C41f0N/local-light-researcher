"""The classic Doom/demoscene fire, rendered into a few terminal cells.

The bottom row is a small hill (mound) of permanent fuel: highest in the
centre and tapering to the sides, so the fire reads as a bonfire instead of a
flat line. The fuel starts black like coal and ignites as heat rises. Heat
then diffuses upward one row at a time, each pixel blending with its
previous value, so the flame takes time to build from embers to a full burn
instead of snapping into shape or translating upward as a single block. A
small rightward wind makes it lean. The palette is a hand-picked orange/red ramp
that ends in bright yellow at the hottest core; heat scales how much fuel is
available, which is what makes the fire grow from embers to a full burn.

On top of that the flame is given a bonfire silhouette: a cone that is full
width at the fuel and narrows to a tip, with a little sway and per-column
jitter so it does not read as a clean geometric shape. The cone is applied
once when rendering, not inside the simulation -- multiplying it into every
row would compound over fourteen rows and starve the flame tip of heat.

One terminal cell shows two pixel rows: the background colour paints the upper
half and the foreground colour paints the glyph. The glyph is ``▄`` (lower half
block), so the two pixels together fill the cell and the flame is continuous.
"""
from __future__ import annotations

import math
import os
import random
import sys
import time

# Black -> maroon -> red -> orange -> gold -> bright yellow. No white: the
# peak should read as a hot yellow core, not a blown-out highlight.
PALETTE = (16, 52, 88, 124, 160, 196, 202, 208, 214, 220, 226)

GLYPH = "▄"
_SOLID = " .:-=+*#%@"

# A cell paints the upper pixel across its whole area, so a low gamma makes the
# whole block glow instead of only the fuel row.
_GAMMA = 0.55

# Tracks the current frame's peak intensity so the yellow/gold bands can be
# relative to the actual heat instead of an absolute (unreachable) threshold.
_CURRENT_PEAK = 255.0

# Lode's divisor is a sum of four neighbours. 0.22 keeps ~88% of the heat per
# row: the taller 14-pixel grid needs a little more retention than the old
# 8-pixel one, otherwise the tip goes out before it reaches the top.
_COOLING = 0.22

# Smoke: pixels below this intensity render as grey smoke instead of fire.
_SMOKE_THRESHOLD = 20
_SMOKE_COLOR = 234  # very dark grey (near-black) smoke in xterm-256

# Fuel grows quadratically with heat, so the first few seconds of warmup are
# embers rather than an already-roaring fire.
_FUEL_EXPONENT = 1.5

# Bonfire silhouette: fraction of the full width at the tip, how quickly the
# cone opens towards the fuel, and how far the flame leans side to side.
_TAPER_TIP = 0.4
_TAPER_POWER = 0.5
_TAPER_SWAY = 1.2


def _taper_width(t: float) -> float:
    """Flame width at height ``t``, 0 at the tip and 1 at the fuel."""
    return _TAPER_TIP + (1.0 - _TAPER_TIP) * t**_TAPER_POWER


def _taper_mask(width: int, height: int) -> list[list[float]]:
    """A soft cone with jittered edges and a slow sideways lean."""
    jitter = [0.88 + 0.24 * random.random() for _ in range(width)]
    phase = random.random() * 6.28
    mask = []
    for y in range(height):
        t = y / (height - 1)
        half = (width / 2) * max(_taper_width(t), 0.10)
        centre = (width - 1) / 2 + _TAPER_SWAY * math.sin(t * 3.0 + phase) * (1 - t)
        row = []
        for x in range(width):
            d = abs(x - centre) / max(half * jitter[x], 0.6)
            row.append((1.0 - d * d) ** 1.4 if d < 1.0 else 0.0)
        mask.append(row)
    return mask


def _color(value: int) -> int:
    """Map a 0-255 intensity to an xterm-256 index through the palette.

    The gamma lifts the dark end so a half-burnt fire still shows colour in
    all four rows, not just the fuel row.
    """
    if value <= 3:
        return PALETTE[0]
    # Relative thresholds: the hottest ~quarter of the current frame is yellow
    # and the next band gold, so yellow is visible at every heat level, not
    # only at full burn.
    peak = _CURRENT_PEAK or 255
    if value >= int(peak * 0.7):
        return PALETTE[-1]  # 226 bright yellow
    if value >= int(peak * 0.45):
        return PALETTE[-2]  # 220 gold
    index = int((value / max(peak * 0.45, 1)) ** _GAMMA * (len(PALETTE) - 3))
    return PALETTE[min(index, len(PALETTE) - 3)]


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
        width: int = 10,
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
        self.mask = _taper_mask(width, height)

    def step(self, heat: float = 1.0, oxygen: float | None = None) -> None:
        """Advance one frame.

        ``heat`` 0..1 controls fuel and flame height; ``oxygen`` (defaulting
        to ``heat``) rises with progress and lets the flame burn taller and
        hotter as it climbs, instead of igniting every row at once.
        """
        heat = max(0.0, min(1.0, heat))
        if oxygen is None:
            oxygen = heat
        oxygen = max(0.0, min(1.0, oxygen))
        w, h = self.width, self.height
        fuel = int(255 * heat**_FUEL_EXPONENT)

        # Permanent fuel at the base: a small hill (mound) of coal that is
        # highest in the centre and tapers to the sides, so the fire reads as a
        # bonfire instead of a flat line. The fuel starts black (coal) and
        # ignites as heat rises. A little jitter keeps the base flickering.
        bottom = self.grid[h - 1]
        centre = (w - 1) / 2.0
        for x in range(w):
            # Hill profile: peaks at the centre, tapers to the sides.
            t = abs(x - centre) / max(centre, 1.0)
            # Wider base (stays high across more columns) with less-powered
            # edges, so the mound reads as a broader bonfire base.
            hill = max(0.1, 1.0 - t ** 3)
            bottom[x] = (
                int((fuel - random.randint(0, max(1, fuel // 16))) * hill)
                if fuel else 0
            )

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
                computed = int(
                    (
                        below[(x - 1 + shift) % w]
                        + below[(x + shift) % w]
                        + below[(x + 1 + shift) % w]
                        + two[(x + shift) % w]
                    )
                    * (self.cooling * (1.0 - 0.25 * oxygen) if self.cooling * (1.0 - 0.25 * oxygen) > 0.10 else 0.10)
                )
                computed -= randint(0, self.decay)
                if computed < 0:
                    computed = 0
                # Blend with the previous value so heat takes time to climb:
                # the flame builds from the base instead of appearing fully
                # formed, and the pattern stays in place rather than scrolling.
                row[x] = (row[x] + computed) // 2

        # Track the frame's peak so _color can make yellow relative to the
        # actual heat, keeping a visible hot core at every heat level.
        global _CURRENT_PEAK
        _CURRENT_PEAK = max(
            self.lit(y, x) for y in range(self.height) for x in range(self.width)
        ) or _CURRENT_PEAK

    # -- rendering -----------------------------------------------------------
    def lit(self, y: int, x: int) -> int:
        """Heat at a pixel after the bonfire silhouette is applied."""
        return int(self.grid[y][x] * self.mask[y][x])

    def rows(self, glyph: str = GLYPH) -> list[str]:
        """ANSI lines, two pixel rows per terminal row.

        Cold cells emit a plain space instead of a black background, so the
        fire stays invisible on light terminals until it actually burns.
        """
        out = []
        for y in range(0, self.height, 2):
            cells = []
            for x in range(self.width):
                up_raw = self.lit(y, x)
                low_raw = self.lit(y + 1, x) if y + 1 < self.height else up_raw
                up = _color(up_raw)
                low = _color(low_raw) if y + 1 < self.height else up
                # Smoke: the coolest non-zero pixels render as grey smoke instead
                # of fire, so the flame tapers into a smoky haze. The threshold
                # is relative to the current peak so smoke only appears at the
                # edges, never replacing the whole flame at low heat.
                smoke_threshold = max(4, int(_CURRENT_PEAK * 0.2))
                if up_raw == 0 and low_raw == 0:
                    cells.append(" ")
                    continue
                if up_raw < smoke_threshold and low_raw < smoke_threshold:
                    smoke = f"\x1b[38;5;{_SMOKE_COLOR}m░"
                    cells.append(f"\x1b[49m{smoke}")
                    continue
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
        """Monochrome rows for ``NO_COLOR`` terminals and pipes."""
        out = []
        for y in range(0, self.height, 2):
            line = []
            for x in range(self.width):
                up = self.lit(y, x)
                low = self.lit(y + 1, x) if y + 1 < self.height else up
                if up == 0 and low == 0:
                    line.append(" ")
                    continue
                smoke_threshold = max(4, int(_CURRENT_PEAK * 0.2))
                if up < smoke_threshold and low < smoke_threshold:
                    line.append("·")
                    continue
                value = max(up, low) / 255
                index = int(value**_GAMMA * (len(_SOLID) - 1))
                line.append(_SOLID[min(index, len(_SOLID) - 1)])
            out.append("".join(line))
        return out

    def ascii(self) -> list[str]:
        """One character per pixel row, for tests and piped snapshots."""
        return [
            "".join(
                "·"
                if 0 < self.lit(y, x) < max(4, int(_CURRENT_PEAK * 0.2))
                else _SOLID[
                    min(self.lit(y, x) * len(_SOLID) // 256, len(_SOLID) - 1)
                ]
                for x in range(self.width)
            )
            for y in range(self.height)
        ]

    def bright_rows(self) -> int:
        """How many rows carry visible fire; used by tests."""
        return sum(
            1
            for y in range(self.height)
            if max(self.lit(y, x) for x in range(self.width)) > 8
        )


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
    # frames: write its rows (each ending in a newline) and move back up.
    rows = len(fire.rows())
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
