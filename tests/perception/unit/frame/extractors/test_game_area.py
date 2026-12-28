"""Unit tests for perception.frame.extractors.game_area (including crop_scale_img)."""
from __future__ import annotations

import unittest

from PIL import Image, ImageDraw

from perception.frame.extractors.game_area import (
    IMG_SIDE,
    UPSCALE_TO,
    content_box,
    crop_scale_img,
)


class TestContentBox(unittest.TestCase):
    def test_detects_bordered_game_area_large_frame(self) -> None:
        # >= 400 px uses reduction factor k=4
        img = Image.new("RGB", (800, 600), (10, 10, 10))
        ImageDraw.Draw(img).rectangle([160, 100, 640, 500], fill=(0, 180, 240))
        box = content_box(img)
        self.assertIsNotNone(box)
        x0, y0, x1, y1 = box
        self.assertLessEqual(x0, 164)
        self.assertLessEqual(y0, 104)
        self.assertGreaterEqual(x1, 636)
        self.assertGreaterEqual(y1, 496)

    def test_detects_bordered_game_area_small_frame(self) -> None:
        # < 400 px uses reduction factor k=1
        img = Image.new("RGB", (200, 150), (15, 15, 15))
        ImageDraw.Draw(img).rectangle([40, 30, 160, 120], fill=(220, 40, 40))
        box = content_box(img)
        self.assertEqual(box, (40.0, 30.0, 161.0, 121.0))

    def test_uniform_frame_returns_centre_point(self) -> None:
        img = Image.new("RGB", (200, 100), (30, 30, 30))
        self.assertEqual(content_box(img), (100.0, 50.0, 100.0, 50.0))

    def test_noisy_border_returns_none(self) -> None:
        img = Image.new("RGB", (100, 100), (20, 20, 20))
        draw = ImageDraw.Draw(img)
        # Put high-contrast stripe along top border (>3% of border ring).
        draw.rectangle([0, 0, 99, 1], fill=(240, 240, 240))
        self.assertIsNone(content_box(img))

    def test_single_isolated_pixel_is_ignored(self) -> None:
        img = Image.new("RGB", (100, 100), (20, 20, 20))
        img.putpixel((50, 50), (255, 0, 0))
        # sum >= 2 threshold ignores single-pixel rows/cols.
        self.assertEqual(content_box(img), (50.0, 50.0, 50.0, 50.0))


class TestCropScaleImg(unittest.TestCase):
    def test_no_fbox_returns_copy_without_mutating_original(self) -> None:
        img = Image.new("RGB", (500, 300), (10, 20, 30))
        out = crop_scale_img(img, None)
        self.assertIsNot(out, img)
        self.assertEqual(out.size, (500, 300))

    def test_crops_to_fbox(self) -> None:
        img = Image.new("RGB", (800, 600), (0, 0, 0))
        ImageDraw.Draw(img).rectangle([100, 100, 600, 500], fill=(0, 255, 0))
        out = crop_scale_img(img, (100, 100, 600, 500))
        self.assertEqual(out.size, (500, 400))
        self.assertEqual(out.getpixel((250, 200)), (0, 255, 0))

    def test_upscales_tiny_frame_capped_at_3x(self) -> None:
        tiny = Image.new("RGB", (100, 80), (255, 0, 0))
        out_tiny = crop_scale_img(tiny, None)
        # 100 -> ceil(448/100)=5 capped to 3 => (300, 240)
        self.assertEqual(out_tiny.size, (300, 240))

        medium = Image.new("RGB", (250, 200), (0, 0, 255))
        out_med = crop_scale_img(medium, None)
        # 250 -> ceil(448/250)=2 => (500, 400)
        self.assertGreaterEqual(max(out_med.size), UPSCALE_TO)
        self.assertEqual(out_med.size, (500, 400))

    def test_downscales_large_frame_to_max_side(self) -> None:
        huge = Image.new("RGB", (2000, 1000), (10, 10, 10))
        out = crop_scale_img(huge, None, max_side=IMG_SIDE)
        self.assertEqual(out.size, (1024, 512))

        custom = crop_scale_img(huge, None, max_side=512)
        self.assertEqual(custom.size, (512, 256))


if __name__ == "__main__":
    unittest.main()
