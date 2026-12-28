"""Unit tests for perception.tracking.extractors.colours.ctl_color_mask."""
from __future__ import annotations

import unittest

import numpy as np

from perception.tracking.extractors.colours import ctl_color_mask


class TestCtlColorMask(unittest.TestCase):
    def test_matches_each_named_colour_and_aliases(self) -> None:
        cases = [
            ((240, 20, 20), "red"),
            ((240, 20, 60), "red"),      # hue >= 340 wraparound
            ((240, 130, 20), "orange"),
            ((240, 230, 20), "yellow"),
            ((20, 220, 40), "green"),
            ((20, 220, 40), "lime"),
            ((20, 210, 220), "cyan"),
            ((20, 210, 220), "aqua"),
            ((20, 60, 240), "blue"),
            ((160, 30, 230), "purple"),
            ((160, 30, 230), "violet"),
            ((240, 60, 190), "pink"),
            ((240, 60, 190), "magenta"),
            ((10, 10, 10), "black"),
            ((10, 10, 10), "dark"),
            ((245, 245, 245), "white"),
            ((120, 120, 120), "gray"),
            ((120, 120, 120), "grey"),
        ]
        for rgb, name in cases:
            with self.subTest(rgb=rgb, name=name):
                img = np.array([[rgb]], dtype=np.int16)
                self.assertTrue(bool(ctl_color_mask(img, name)[0, 0]))

    def test_case_and_whitespace_insensitive(self) -> None:
        img = np.array([[(240, 20, 20)]], dtype=np.int16)
        self.assertTrue(bool(ctl_color_mask(img, "  RED ")[0, 0]))

    def test_unknown_colour_returns_all_false(self) -> None:
        img = np.full((8, 8, 3), 120, dtype=np.int16)
        mask = ctl_color_mask(img, "octarine")
        self.assertEqual(mask.shape, (8, 8))
        self.assertEqual(mask.dtype, bool)
        self.assertFalse(mask.any())

    def test_low_saturation_does_not_match_chromatic_colour(self) -> None:
        img = np.array([[(140, 130, 130)]], dtype=np.int16)
        self.assertFalse(bool(ctl_color_mask(img, "red")[0, 0]))
        self.assertTrue(bool(ctl_color_mask(img, "gray")[0, 0]))


if __name__ == "__main__":
    unittest.main()
