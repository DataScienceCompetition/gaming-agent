"""Configurable image transforms.

Dedicated place to experiment with frame preprocessing (cropping,
quantizing, contrast, grayscale, resizing) before passing frames to `Scene`
or a model.
"""
from __future__ import annotations

import io

from PIL import Image, ImageEnhance

from .config import ImageTransformConfig


def apply_transforms(jpeg: bytes, cfg: ImageTransformConfig) -> bytes:
    """Apply crop/contrast/grayscale/quantize transforms and return JPEG bytes."""
    image = Image.open(io.BytesIO(jpeg)).convert("RGB")
    w, h = image.size

    left = int(max(0.0, min(0.45, cfg.crop_left)) * w)
    top = int(max(0.0, min(0.45, cfg.crop_top)) * h)
    right = int(w - max(0.0, min(0.45, cfg.crop_right)) * w)
    bottom = int(h - max(0.0, min(0.45, cfg.crop_bottom)) * h)
    if right > left + 16 and bottom > top + 16:
        image = image.crop((left, top, right, bottom))

    if cfg.grayscale:
        image = image.convert("L").convert("RGB")

    if abs(cfg.contrast - 1.0) > 1e-3:
        image = ImageEnhance.Contrast(image).enhance(max(0.2, min(3.0, cfg.contrast)))

    if cfg.quantize_colors and cfg.quantize_colors >= 2:
        image = image.quantize(colors=int(cfg.quantize_colors)).convert("RGB")

    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return buf.getvalue()
