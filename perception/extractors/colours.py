"""Colour classification: RGB pixel -> named colour."""
from __future__ import annotations

import colorsys

import numpy as np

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


_COLOUR_ALIASES = {
    "grey": "gray",
    "violet": "purple",
    "magenta": "pink",
    "aqua": "cyan",
    "lime": "green",
    "dark": "black",
}

_CTL_HUE_RANGES = {
    "orange": (18.0, 45.0),
    "yellow": (45.0, 72.0),
    "green": (72.0, 165.0),
    "cyan": (165.0, 200.0),
    "blue": (200.0, 260.0),
    "purple": (260.0, 305.0),
    "pink": (305.0, 340.0),
}


def ctl_color_mask(img: np.ndarray, name: str) -> np.ndarray:
    """Vectorized hue/saturation mask for a named colour (ported from v40 Cell 10)."""
    nm = _COLOUR_ALIASES.get(str(name).strip().lower(), str(name).strip().lower())
    r = img[..., 0].astype(np.float32)
    g = img[..., 1].astype(np.float32)
    b = img[..., 2].astype(np.float32)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    df = mx - mn
    if nm == "black":
        return mx < 45.0
    if nm == "white":
        return (mx > 210.0) & (df < 42.0)
    if nm == "gray":
        return (mx >= 45.0) & (mx <= 210.0) & (df < 28.0)
    sat = df / np.maximum(mx, 1.0)
    alive = (mx > 55.0) & (df > 26.0) & (sat > 0.25)
    h = np.zeros_like(mx)
    nz = df > 1e-3
    m_r = nz & (mx == r)
    m_g = nz & (~m_r) & (mx == g)
    m_b = nz & (~m_r) & (~m_g)
    h[m_r] = (60.0 * ((g[m_r] - b[m_r]) / df[m_r])) % 360.0
    h[m_g] = 60.0 * ((b[m_g] - r[m_g]) / df[m_g]) + 120.0
    h[m_b] = 60.0 * ((r[m_b] - g[m_b]) / df[m_b]) + 240.0
    if nm == "red":
        return alive & ((h < 18.0) | (h >= 340.0))
    bounds = _CTL_HUE_RANGES.get(nm)
    if bounds is not None:
        lo, hi = bounds
        return alive & (h >= lo) & (h < hi)
    return np.zeros(img.shape[:2], dtype=bool)
