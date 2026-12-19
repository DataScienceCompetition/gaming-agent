"""Configurable image transforms & visual debug overlays.

This is the dedicated place to experiment with frame preprocessing (cropping,
quantizing, contrast, grayscale, resizing) before passing frames to `Scene`
or a model, and to render diagnostic overlays for the local gaming interface.
"""
from __future__ import annotations

import io
from dataclasses import asdict, dataclass

from PIL import Image, ImageDraw, ImageEnhance

from .scene import GRID, Scene


@dataclass
class ImageTransformConfig:
    """Parameters for preprocessing raw game frames before perception."""

    crop_top: float = 0.0
    crop_bottom: float = 0.0
    crop_left: float = 0.0
    crop_right: float = 0.0
    contrast: float = 1.0
    grayscale: bool = False
    quantize_colors: int = 0  # 0 disables quantization
    show_grid: bool = True
    show_salient: bool = True
    highlight_colour: str = ""  # e.g. "cyan", "red", or ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> ImageTransformConfig:
        valid = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)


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


def render_debug_overlay(
    transformed_jpeg: bytes,
    scene: Scene,
    cfg: ImageTransformConfig,
    pointer: tuple[float, float] | None = None,
) -> bytes:
    """Draw perception grid, salient targets, colour cells, and pointer onto the frame."""
    image = Image.open(io.BytesIO(transformed_jpeg)).convert("RGB")
    draw = ImageDraw.Draw(image)
    w, h = image.size
    cols, rows = GRID

    if cfg.show_grid:
        step_x = max(1, cols // 12)
        step_y = max(1, rows // 10)
        for cx in range(0, cols, step_x):
            x = int(cx / cols * w)
            draw.line([(x, 0), (x, h)], fill=(60, 75, 95), width=1)
        for cy in range(0, rows, step_y):
            y = int(cy / rows * h)
            draw.line([(0, y), (w, y)], fill=(60, 75, 95), width=1)

    if cfg.highlight_colour:
        cells = scene.colours().get(cfg.highlight_colour, [])
        cell_w = max(2, int(w / cols))
        cell_h = max(2, int(h / rows))
        for cx, cy in cells:
            px, py = int(cx * w), int(cy * h)
            draw.rectangle(
                [px - cell_w // 2, py - cell_h // 2, px + cell_w // 2, py + cell_h // 2],
                outline=(255, 255, 0),
                width=1,
            )

    if cfg.show_salient:
        salient = scene.salient()
        palette = {"salient-big": (255, 80, 120), "salient-near": (80, 240, 160)}
        for name, (sx, sy) in salient.items():
            px, py = int(sx * w), int(sy * h)
            color = palette.get(name, (255, 255, 255))
            r = 10
            draw.ellipse([px - r, py - r, px + r, py + r], outline=color, width=2)
            draw.line([(px - r - 4, py), (px + r + 4, py)], fill=color, width=1)
            draw.line([(px, py - r - 4), (px, py + r + 4)], fill=color, width=1)
            draw.text((min(w - 90, px + 12), max(4, py - 8)), name, fill=color)

    if pointer is not None:
        px, py = int(pointer[0] * w), int(pointer[1] * h)
        draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(255, 210, 60), outline=(0, 0, 0))

    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=90)
    return buf.getvalue()
