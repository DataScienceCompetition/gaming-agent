"""Unit tests for perception.tracking.extractors.motion."""
from __future__ import annotations

import unittest

import numpy as np

from perception.tracking.extractors.blobs import CTL_TOL
from perception.tracking.extractors.motion import (
    CTL_STILL_PX,
    ctl_motion_mask,
    ctl_still,
)


class TestCtlMotion(unittest.TestCase):
    def test_motion_mask_detects_per_channel_exceeding_tol(self) -> None:
        a = np.zeros((4, 4, 3), dtype=np.int16)
        b = a.copy()
        b[0, 0, 0] = CTL_TOL      # equal to tol -> NOT moving
        b[0, 1, 0] = CTL_TOL + 1  # red > tol
        b[1, 0, 1] = CTL_TOL + 1  # green > tol
        b[2, 2, 2] = CTL_TOL + 1  # blue > tol
        mask = ctl_motion_mask(b, a)
        self.assertEqual(int(mask.sum()), 3)
        self.assertFalse(bool(mask[0, 0]))
        self.assertTrue(bool(mask[0, 1]))
        self.assertTrue(bool(mask[1, 0]))
        self.assertTrue(bool(mask[2, 2]))

    def test_ctl_still_boundary_at_still_px(self) -> None:
        a = np.zeros((16, 16, 3), dtype=np.int16)
        b = a.copy()
        # CTL_STILL_PX - 1 changed pixels => still
        b[0, : CTL_STILL_PX - 1] = 200
        self.assertTrue(ctl_still(a, b))
        # CTL_STILL_PX changed pixels => not still
        b[0, CTL_STILL_PX - 1] = 200
        self.assertFalse(ctl_still(a, b))

    def test_ctl_still_handles_none_and_shape_mismatch(self) -> None:
        a = np.zeros((16, 16, 3), dtype=np.int16)
        b = np.zeros((8, 8, 3), dtype=np.int16)
        self.assertFalse(ctl_still(None, a))
        self.assertFalse(ctl_still(a, None))
        self.assertFalse(ctl_still(a, b))


if __name__ == "__main__":
    unittest.main()
