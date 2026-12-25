"""Generic perception from pixels, with no model: one Scene per frame.

Extracted from the GGA notebook's `o1_perception.py`.
A Scene reduces a JPEG frame to GRID cells and answers:
  - did the screen change (`signature`, `distance`)
  - is this a known menu screen (`ink`, `ink_match`)
  - where are rare-colour blobs (`salient`)
  - where is a named colour, and which way is it from the player (`colours`, `player`, `nearest`, `direction_keys`)
"""
from __future__ import annotations

import io
from collections import Counter

from PIL import Image

from .extractors.blobs import extract_salient
from .extractors.colours import extract_colours
from .extractors.positions import nearest_cell, track_player

GRID = (96, 60)
RARE_SHARE = 0.04
CENTRE_HOLE = 0.06
INK_SHARE = 0.10
MIN_INK = 0.01
PLAYER_HOLE = 0.06
TOUCH = 0.025
AXIS_SHARE = 0.4

COLOURS = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "white", "black")

class Scene:
    """Grid-reduced representation of a single JPEG frame."""

    def __init__(self, jpeg: bytes):
        image = Image.open(io.BytesIO(jpeg))
        image.draft("RGB", (GRID[0] * 4, GRID[1] * 4))

        self.pixels = list(image.convert("RGB").resize(GRID, Image.NEAREST).getdata())
        self.buckets = [(r >> 5, g >> 5, b >> 5) for r, g, b in self.pixels]
        self._counts = Counter(self.buckets)
        self.background = self._counts.most_common(1)[0][0]
        self._signature = self._salient = self._colours = self._ink = None

    def signature(self) -> dict[tuple[int, int, int], float]:
        if self._signature is None:
            counts = Counter((r >> 1, g >> 1, b >> 1) for r, g, b in self.buckets)
            self._signature = {k: n / len(self.buckets) for k, n in counts.items()}
        return self._signature

    def distance(self, other: Scene) -> float:
        a, b = self.signature(), other.signature()
        return sum(abs(a.get(k, 0) - b.get(k, 0)) for k in set(a) | set(b)) / 2

    def ink(self) -> list[int]:
        """Indices of non-background cells that make up the screen's layout."""
        if self._ink is None:
            limit = INK_SHARE * len(self.buckets)
            self._ink = [i for i, bucket in enumerate(self.buckets) if self._counts[bucket] < limit]
        return self._ink

    def ink_match(self, menu: Scene) -> float:
        """Share of `menu`'s non-background cells that this frame still shows."""
        ink = menu.ink()
        if len(ink) < MIN_INK * len(menu.buckets):
            return 0.0
        return sum(self.buckets[i] == menu.buckets[i] for i in ink) / len(ink)

    def salient(self) -> dict[str, tuple[float, float]]:
        """{'salient-near': (x, y), 'salient-big': (x, y)} as frame fractions."""
        if self._salient is None:
            self._salient = extract_salient(
                self.buckets, self._counts, *GRID, RARE_SHARE, CENTRE_HOLE
            )
        return self._salient

    def colours(self) -> dict[str, list[tuple[float, float]]]:
        """{colour name: [(x, y), ...]} cell centres as frame fractions."""
        if self._colours is None:
            self._colours = extract_colours(
                self.pixels, self.buckets, self.background, *GRID
            )
        return self._colours

    def player(self, colour: str | None, previous: tuple[float, float] | None) -> tuple[float, float]:
        """The player's position: the cell of `colour` nearest where it was."""
        return track_player(self.colours(), colour, previous)

    def nearest(self, colour: str, origin: tuple[float, float], hole: float = 0.0):
        """(distance, dx, dy) from `origin` to nearest cell of `colour`, or None."""
        return nearest_cell(self.colours().get(colour), origin, hole)


def direction_keys(dx: float, dy: float, keys4: tuple[str, str, str, str]) -> list[str]:
    """Return direction keys for a move along (dx, dy); keys4 is (left, right, up, down)."""
    length = (dx * dx + dy * dy) ** 0.5
    if length < TOUCH:
        return []
    left, right, up, down = keys4
    out = []
    if abs(dx) >= AXIS_SHARE * length:
        out.append(right if dx > 0 else left)
    if abs(dy) >= AXIS_SHARE * length:
        out.append(down if dy > 0 else up)
    return out
