"""Test harness: build a Scene from a frame (JPEG bytes).

Shared fixture for P2-3 (solver tests), P2-5 (picker tests) and
P3-4b (two-tier tests). Mirrors the two perception steps in
``Pipeline.process`` (perception/pipeline.py) without
needing an ``Observation``: ``apply_transforms`` then ``Scene``.
"""
from __future__ import annotations

import io

from PIL import Image, ImageDraw

from perception import ImageTransformConfig, Scene, apply_transforms

__all__ = ["scene_from_jpeg", "synthetic_jpeg"]


def scene_from_jpeg(
    jpeg: bytes, config: ImageTransformConfig | None = None
) -> Scene:
    """Build a Scene from raw JPEG frame bytes."""
    return Scene(apply_transforms(jpeg, config or ImageTransformConfig()))


def synthetic_jpeg(
    green_at: tuple[float, float] = (0.2, 0.5),
    cyan_at: tuple[float, float] = (0.8, 0.5),
    *,
    size: tuple[int, int] = (960, 600),
    square: int = 96,
) -> bytes:
    """Deterministic JPEG: dark background, one green and one cyan square.

    ``green_at``/``cyan_at`` are frame fractions in ``[0, 1]``. Colours are
    saturated so ``Scene.colours()`` classifies them reliably after the
    JPEG round-trip in ``apply_transforms``.
    """
    image = Image.new("RGB", size, (24, 24, 32))
    draw = ImageDraw.Draw(image)
    for centre, colour in ((green_at, (0, 200, 0)), (cyan_at, (0, 200, 200))):
        x, y = centre[0] * size[0], centre[1] * size[1]
        draw.rectangle(
            [x - square / 2, y - square / 2, x + square / 2, y + square / 2],
            fill=colour,
        )
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=95)
    return buf.getvalue()
