"""Unit tests for perception.frame.extractors.view.ctl_view."""
from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from perception.frame.extractors.view import CTL_SIDE, ctl_view


class TestCtlView(unittest.TestCase):
    def test_small_image_returns_exact_int16_pixels(self) -> None:
        img = Image.new("RGB", (64, 48), (12, 34, 56))
        img.putpixel((10, 20), (200, 10, 5))
        view = ctl_view(img)
        self.assertEqual(view.dtype, np.int16)
        self.assertEqual(view.shape, (48, 64, 3))
        self.assertEqual(tuple(view[20, 10]), (200, 10, 5))
        self.assertEqual(tuple(view[0, 0]), (12, 34, 56))

    def test_large_image_downsamples_and_keeps_most_distinct_pixel(self) -> None:
        img = Image.new("RGB", (512, 512), (20, 20, 20))
        img.putpixel((201, 301), (255, 0, 128))
        view = ctl_view(img)
        self.assertEqual(view.dtype, np.int16)
        self.assertEqual(view.shape, (CTL_SIDE, CTL_SIDE, 3))
        # Block (301 // 2, 201 // 2) = (150, 100) must keep the bright pixel.
        self.assertEqual(tuple(view[150, 100]), (255, 0, 128))

    def test_fbox_crops_before_downsampling(self) -> None:
        img = Image.new("RGB", (200, 200), (0, 0, 0))
        img.paste(Image.new("RGB", (80, 60), (10, 220, 30)), (50, 70))
        view = ctl_view(img, fbox=(50, 70, 130, 130))
        self.assertEqual(view.shape, (60, 80, 3))
        self.assertTrue((view == np.array([10, 220, 30], dtype=np.int16)).all())

    def test_converts_non_rgb_mode(self) -> None:
        img = Image.new("RGBA", (32, 32), (100, 150, 200, 128))
        view = ctl_view(img)
        self.assertEqual(view.shape, (32, 32, 3))
        self.assertEqual(tuple(view[0, 0]), (100, 150, 200))


if __name__ == "__main__":
    unittest.main()
