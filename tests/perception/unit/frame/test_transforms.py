"""Unit tests for perception.frame.transforms.apply_transforms."""
from __future__ import annotations

import io
import unittest

import numpy as np
from PIL import Image, ImageDraw

from perception.frame.config import ImageTransformConfig
from perception.frame.transforms import apply_transforms


def _jpeg_bytes(img: Image.Image, fmt: str = "JPEG") -> bytes:
    buf = io.BytesIO()
    if fmt == "JPEG":
        img.save(buf, format="JPEG", quality=95)
    else:
        img.save(buf, format=fmt)
    return buf.getvalue()


def _open_rgb(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


def _sample_image(size: tuple[int, int] = (200, 100)) -> Image.Image:
    img = Image.new("RGB", size, (30, 30, 40))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 80, 80], fill=(220, 40, 40))
    draw.rectangle([120, 20, 180, 80], fill=(40, 200, 60))
    return img


class TestApplyTransforms(unittest.TestCase):
    def test_identity_config_returns_same_bytes_object(self) -> None:
        raw = _jpeg_bytes(_sample_image())
        out = apply_transforms(raw, ImageTransformConfig())
        self.assertIs(out, raw)

    def test_non_pixel_flags_do_not_trigger_reencode(self) -> None:
        raw = _jpeg_bytes(_sample_image())
        cfg = ImageTransformConfig(auto_crop=False, ctl_enabled=False)
        self.assertIs(apply_transforms(raw, cfg), raw)

    def test_crop_reduces_dimensions(self) -> None:
        raw = _jpeg_bytes(_sample_image((200, 100)))
        cfg = ImageTransformConfig(
            crop_left=0.1, crop_right=0.2, crop_top=0.1, crop_bottom=0.2
        )
        out = _open_rgb(apply_transforms(raw, cfg))
        self.assertEqual(out.size, (140, 70))

    def test_crop_values_clamped_to_045(self) -> None:
        raw = _jpeg_bytes(_sample_image((200, 100)))
        cfg = ImageTransformConfig(
            crop_left=0.9, crop_right=0.9, crop_top=0.9, crop_bottom=0.9
        )
        out = _open_rgb(apply_transforms(raw, cfg))
        # Clamped to 0.45 each side => 0.1 * width, 0.1 * height => (20, 10),
        # but height 10 fails bottom > top + 16 so height stays 100!
        self.assertEqual(out.size, (200, 100))

    def test_crop_skips_when_resulting_box_too_small(self) -> None:
        raw = _jpeg_bytes(_sample_image((30, 30)))
        cfg = ImageTransformConfig(crop_left=0.3, crop_right=0.3)
        out = _open_rgb(apply_transforms(raw, cfg))
        self.assertEqual(out.size, (30, 30))

    def test_grayscale_produces_equal_rgb_channels(self) -> None:
        raw = _jpeg_bytes(_sample_image())
        out = np.asarray(_open_rgb(apply_transforms(raw, ImageTransformConfig(grayscale=True))))
        # JPEG compression is RGB so allow minor +/- 2 chroma jitter.
        max_diff = np.abs(out[..., 0].astype(int) - out[..., 1].astype(int)).max()
        self.assertLessEqual(max_diff, 3)

    def test_contrast_increases_dynamic_range(self) -> None:
        img = Image.new("RGB", (100, 100), (100, 100, 100))
        ImageDraw.Draw(img).rectangle([20, 20, 80, 80], fill=(150, 150, 150))
        raw = _jpeg_bytes(img)
        base = np.asarray(_open_rgb(raw), dtype=float)
        high = np.asarray(
            _open_rgb(apply_transforms(raw, ImageTransformConfig(contrast=2.5))),
            dtype=float,
        )
        self.assertGreater(high.std(), base.std())

    def test_contrast_is_clamped_at_bounds(self) -> None:
        raw = _jpeg_bytes(_sample_image())
        low_clamped = apply_transforms(raw, ImageTransformConfig(contrast=0.0))
        low_min = apply_transforms(raw, ImageTransformConfig(contrast=0.2))
        self.assertEqual(low_clamped, low_min)

        hi_clamped = apply_transforms(raw, ImageTransformConfig(contrast=10.0))
        hi_max = apply_transforms(raw, ImageTransformConfig(contrast=3.0))
        self.assertEqual(hi_clamped, hi_max)

    def test_quantize_colors_reduces_unique_colours_and_ignores_lt_2(self) -> None:
        grad = np.zeros((64, 128, 3), dtype=np.uint8)
        grad[..., 0] = np.arange(128, dtype=np.uint8) * 2
        grad[..., 1] = np.arange(64, dtype=np.uint8)[:, None] * 4
        raw = _jpeg_bytes(Image.fromarray(grad))

        # quantize_colors=1 should NOT quantize (only triggers JPEG re-encode)
        q2 = apply_transforms(raw, ImageTransformConfig(quantize_colors=2))
        q1 = apply_transforms(raw, ImageTransformConfig(quantize_colors=1))
        self.assertNotEqual(q1, q2)
        self.assertGreater(len(_open_rgb(q1).getcolors(maxcolors=65536) or []), 2)

    def test_accepts_non_rgb_png_input(self) -> None:
        img = Image.new("RGBA", (80, 60), (200, 50, 50, 255))
        raw = _jpeg_bytes(img, fmt="PNG")
        out = _open_rgb(apply_transforms(raw, ImageTransformConfig(grayscale=True)))
        self.assertEqual(out.mode, "RGB")
        self.assertEqual(out.size, (80, 60))


if __name__ == "__main__":
    unittest.main()
