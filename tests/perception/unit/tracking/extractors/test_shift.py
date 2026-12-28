"""Unit tests for perception.tracking.extractors.shift.ctl_scene_shift."""
from __future__ import annotations

import unittest

import numpy as np

from perception.tracking.extractors.shift import ctl_scene_shift


class TestCtlSceneShift(unittest.TestCase):
    def test_none_or_shape_mismatch_returns_zero_strength(self) -> None:
        a = np.zeros((32, 32, 3), dtype=np.int16)
        b = np.zeros((16, 16, 3), dtype=np.int16)
        self.assertEqual(ctl_scene_shift(None, a), (0, 0, 0.0))
        self.assertEqual(ctl_scene_shift(a, None), (0, 0, 0.0))
        self.assertEqual(ctl_scene_shift(a, b), (0, 0, 0.0))

    def test_identical_frames_return_zero_shift_full_confidence(self) -> None:
        rng = np.random.default_rng(1)
        a = rng.integers(0, 255, size=(64, 64, 3), dtype=np.int16)
        self.assertEqual(ctl_scene_shift(a, a.copy()), (0, 0, 1.0))

    def test_detects_known_translation(self) -> None:
        rng = np.random.default_rng(42)
        base = rng.integers(0, 255, size=(80, 80, 3), dtype=np.int16)
        shifted = np.roll(base, shift=(6, -4), axis=(1, 0))
        dx, dy, strength = ctl_scene_shift(base, shifted)
        self.assertEqual((dx, dy), (6, -4))
        self.assertGreater(strength, 0.5)

    def test_static_hud_mask_does_not_block_scroll_detection(self) -> None:
        rng = np.random.default_rng(99)
        base = rng.integers(0, 255, size=(80, 80, 3), dtype=np.int16)
        shifted = np.roll(base, shift=(5, 0), axis=(1, 0))
        # Paint a fixed top HUD band identical in both frames.
        hud = np.full((12, 80, 3), 255, dtype=np.int16)
        base[:12] = hud
        shifted[:12] = hud
        static = np.zeros((80, 80), dtype=bool)
        static[:12] = True
        dx, dy, strength = ctl_scene_shift(base, shifted, static=static)
        self.assertEqual((dx, dy), (5, 0))
        self.assertGreater(strength, 0.5)


if __name__ == "__main__":
    unittest.main()
