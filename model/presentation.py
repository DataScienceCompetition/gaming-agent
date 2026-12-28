"""VLM coach prompt formatting & visual diff presentation (ported from v40 Cell 10).

Pure presentation layer: consumes `TrackedFrame` / `PaletteSummary` produced by
`perception.tracking` without calling any perception extractors directly.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from gga.schemas import TrackedFrame

DIFF_EPS = 24
DIFF_MIN_SHARE = 0.0005


def diff_images(prev: Image.Image | None, cur: Image.Image | None) -> Image.Image | None:
    """Changed pixels in colour on dark grey; None when (almost) nothing changed or sizes differ."""
    if prev is None or cur is None:
        return None
    try:
        a = np.asarray(prev.convert("RGB"), dtype=np.int16)
        b = np.asarray(cur.convert("RGB"), dtype=np.int16)
        if a.shape != b.shape:
            return None
        mask = np.abs(a - b).max(axis=2) > DIFF_EPS
        if mask.mean() < DIFF_MIN_SHARE:
            return None
        out = (b.mean(axis=2, keepdims=True).repeat(3, axis=2) * 0.18 + 12).astype(np.uint8)
        out[mask] = b[mask].astype(np.uint8)
        return Image.fromarray(out)
    except Exception:
        return None


def describe_player(tracked: TrackedFrame) -> str:
    """One-line coach summary about the identified player track."""
    b = tracked.player_blob
    if b is not None:
        return (
            f"  player (its motion followed your movement keys over {tracked.player_hist_len} observations): "
            f"{b!r} rgb({b.r},{b.g},{b.b}) = s.me()"
        )
    if tracked.moves < 8:
        return "  player: not identified yet (s.me() is None until movement keys have moved it)"
    if tracked.follow:
        return (
            "  player: the scene scrolls against your movement keys, so the camera follows the player, who "
            "keeps its place on screen (usually near the middle; s.me() is None: steer by the scene)"
        )
    return "  player: no object followed the movement keys (s.me() is None; find it by colour)"


def format_palette(tracked: TrackedFrame) -> str:
    """Format a TrackedFrame's PaletteSummary and player status for the VLM coach prompt."""
    lines: list[str] = []
    p = tracked.palette
    if p is not None:
        if p.background is not None:
            (r, g, b), share = p.background
            lines.append(f"  background ({r},{g},{b}) {share:.0%}")
        for (r, g, b), share, bl in p.colours:
            more = f" (+{len(bl) - 6} more)" if len(bl) > 6 else ""
            lines.append(f"  ({r},{g},{b}) {100 * share:.1f}%: " + " ".join(map(repr, bl[:6])) + more)
        if p.has_motion:
            lines.append("  moving now: " + (" ".join(map(repr, p.moving)) if p.moving else "nothing"))
            if p.moving_colours:
                m_parts = [
                    f"({mr},{mg},{mb}): " + " ".join(map(repr, mbl[:2]))
                    for (mr, mg, mb), mbl in p.moving_colours
                ]
                lines.append("  moving colours: " + " | ".join(m_parts))
    lines.append(describe_player(tracked))
    return "\n".join(lines)
