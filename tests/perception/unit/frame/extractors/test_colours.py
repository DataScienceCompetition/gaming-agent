"""Unit tests for perception.frame.extractors.colours."""
from __future__ import annotations

import unittest

from perception.frame.extractors.colours import colour_name, extract_colours


class TestFrameColours(unittest.TestCase):
    def test_colour_name_all_hues_and_wraparound(self) -> None:
        cases = [
            ((230, 20, 20), "red"),
            ((230, 20, 60), "red"),       # h > 0.93 wrap-around red
            ((240, 120, 20), "orange"),
            ((240, 220, 20), "yellow"),
            ((20, 210, 40), "green"),
            ((20, 200, 200), "cyan"),
            ((20, 60, 230), "blue"),
            ((150, 30, 220), "purple"),
            ((240, 80, 190), "pink"),
        ]
        for rgb, expected in cases:
            with self.subTest(rgb=rgb):
                self.assertEqual(colour_name(*rgb), expected)

    def test_colour_name_achromatic_and_low_sat_value(self) -> None:
        cases = [
            ((0, 0, 0), "black"),
            ((40, 40, 40), "black"),      # v = 40/255 < 0.16
            ((255, 255, 255), "white"),
            ((220, 225, 225), "white"),   # s < 0.18, v > 0.85
            ((128, 128, 128), None),      # mid grey
            ((210, 210, 210), None),      # v <= 0.85
            ((180, 140, 140), None),      # s < 0.35
            ((70, 20, 20), None),         # v < 0.3
        ]
        for rgb, expected in cases:
            with self.subTest(rgb=rgb):
                self.assertEqual(colour_name(*rgb), expected)

    def test_extract_colours_excludes_background_and_returns_cell_centres(self) -> None:
        bg_px = (10, 10, 10)
        bg_b = (0, 0, 0)
        pixels = [
            bg_px, (240, 20, 20),
            (128, 128, 128), (20, 200, 40),
        ]
        buckets = [(r >> 5, g >> 5, b >> 5) for r, g, b in pixels]
        out = extract_colours(pixels, buckets, bg_b, cols=2, rows=2)
        self.assertEqual(set(out), {"red", "green"})
        self.assertEqual(out["red"], [(0.75, 0.25)])
        self.assertEqual(out["green"], [(0.75, 0.75)])

    def test_extract_colours_all_background_returns_empty(self) -> None:
        pixels = [(20, 20, 20)] * 4
        buckets = [(0, 0, 0)] * 4
        self.assertEqual(extract_colours(pixels, buckets, (0, 0, 0), 2, 2), {})


if __name__ == "__main__":
    unittest.main()
