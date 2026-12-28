"""Unit tests for perception.tracking.extractors.palette.extract_palette."""
from __future__ import annotations

import unittest

import numpy as np

from perception.tracking.extractors.palette import extract_palette


class TestExtractPalette(unittest.TestCase):
    def test_extracts_background_and_foreground_colours_without_prev(self) -> None:
        cur = np.full((64, 64, 3), (10, 10, 20), dtype=np.int16)
        cur[10:20, 10:20] = (230, 30, 30)   # red square
        cur[40:50, 40:50] = (20, 220, 40)   # green square
        pal = extract_palette(cur)
        self.assertIsNotNone(pal.background)
        bg_rgb, bg_share = pal.background
        self.assertEqual(bg_rgb, (10, 10, 20))
        self.assertGreater(bg_share, 0.9)
        self.assertEqual(len(pal.colours), 2)
        self.assertFalse(pal.has_motion)
        self.assertEqual(pal.moving, [])
        self.assertEqual(pal.moving_colours, [])

    def test_populates_moving_and_moving_colours_when_prev_given(self) -> None:
        prev = np.full((64, 64, 3), (10, 10, 20), dtype=np.int16)
        prev[10:18, 10:18] = (230, 30, 30)
        cur = np.full((64, 64, 3), (10, 10, 20), dtype=np.int16)
        cur[10:18, 22:30] = (230, 30, 30)  # moved right

        pal = extract_palette(cur, prev=prev)
        self.assertTrue(pal.has_motion)
        self.assertGreaterEqual(len(pal.moving), 1)
        # Moving red pixels are distinct from background so moving_colours populated.
        self.assertGreaterEqual(len(pal.moving_colours), 1)
        mr, mg, mb = pal.moving_colours[0][0]
        self.assertGreater(mr, 200)
        self.assertLess(mg, 60)

    def test_respects_k_limit_and_mismatched_prev_shape(self) -> None:
        cur = np.zeros((64, 64, 3), dtype=np.int16)
        for i in range(6):
            cur[i * 10 : i * 10 + 8, 10:18] = (i * 40, 200 - i * 30, 100)
        pal = extract_palette(cur, prev=np.zeros((16, 16, 3), dtype=np.int16), k=2)
        self.assertLessEqual(len(pal.colours), 2)
        self.assertFalse(pal.has_motion)

    def test_propagates_static_mask_into_blobs(self) -> None:
        cur = np.full((64, 64, 3), (10, 10, 10), dtype=np.int16)
        cur[10:20, 10:20] = (230, 30, 30)
        static = np.ones((64, 64), dtype=bool)
        pal = extract_palette(cur, static=static)
        self.assertEqual(len(pal.colours), 1)
        self.assertTrue(pal.colours[0][2][0].static)


if __name__ == "__main__":
    unittest.main()
