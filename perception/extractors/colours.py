"""Colour classification: RGB pixel -> named colour."""
from __future__ import annotations

import colorsys

_HUES = (
    (0.042, "red"),
    (0.125, "orange"),
    (0.19, "yellow"),
    (0.46, "green"),
    (0.53, "cyan"),
    (0.70, "blue"),
    (0.80, "purple"),
    (0.93, "pink"),
    (1.01, "red"),
)


def colour_name(r: int, g: int, b: int) -> str | None:
    """Map an RGB pixel to one of the named colours, or None if unsaturated/mid-grey."""
    h, s, v = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
    if v < 0.16:
        return "black"
    if s < 0.18:
        return "white" if v > 0.85 else None
    if s < 0.35 or v < 0.3:
        return None
    return next(name for limit, name in _HUES if h < limit)


def extract_colours(
    pixels: list[tuple[int, int, int]],
    buckets: list[tuple[int, int, int]],
    background: tuple[int, int, int],
    cols: int,
    rows: int,
) -> dict[str, list[tuple[float, float]]]:
    """{colour name: [(x, y), ...]} cell centres as frame fractions, background excluded."""
    out: dict[str, list[tuple[float, float]]] = {}
    for i, (pixel, bucket) in enumerate(zip(pixels, buckets)):
        if bucket == background:
            continue
        name = colour_name(*pixel)
        if name:
            out.setdefault(name, []).append(((i % cols + 0.5) / cols, (i // cols + 0.5) / rows))
    return out
