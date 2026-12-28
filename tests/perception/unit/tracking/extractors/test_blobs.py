"""Unit tests for perception.tracking.extractors.blobs.ctl_blobs."""
from __future__ import annotations

import unittest

import numpy as np

from gga.schemas import Blob
from perception.tracking.extractors.blobs import ctl_blobs


class TestCtlBlobs(unittest.TestCase):
    def test_empty_mask_returns_empty(self) -> None:
        mask = np.zeros((32, 32), dtype=bool)
        self.assertEqual(ctl_blobs(mask), [])

    def test_single_blob_geometry_and_rgb(self) -> None:
        img = np.zeros((100, 100, 3), dtype=np.int16)
        img[20:40, 10:30] = (200, 100, 50)
        mask = img[..., 0] > 100
        blobs = ctl_blobs(mask, img=img)
        self.assertEqual(len(blobs), 1)
        b = blobs[0]
        self.assertIsInstance(b, Blob)
        self.assertEqual(b.n, 400)
        self.assertEqual(b.rgb, (200, 100, 50))
        self.assertEqual((b.x0, b.y0, b.x1, b.y1), (100, 200, 299, 399))
        self.assertEqual((b.w, b.h), (200, 200))
        self.assertFalse(b.static)

    def test_sorted_largest_first_with_min_n_and_limit(self) -> None:
        mask = np.zeros((64, 64), dtype=bool)
        mask[0:2, 0:2] = True       # n=4
        mask[20:26, 20:26] = True   # n=36
        mask[40:44, 40:44] = True   # n=16

        all_blobs = ctl_blobs(mask)
        self.assertEqual([b.n for b in all_blobs], [36, 16, 4])
        self.assertEqual([b.n for b in ctl_blobs(mask, min_n=10)], [36, 16])
        self.assertEqual([b.n for b in ctl_blobs(mask, limit=2)], [36, 16])

    def test_8_connected_4px_cell_merges_diagonals(self) -> None:
        mask = np.zeros((32, 32), dtype=bool)
        mask[0:4, 0:4] = True
        mask[4:8, 4:8] = True  # diagonally touching 4px cell
        blobs = ctl_blobs(mask)
        self.assertEqual(len(blobs), 1)
        self.assertEqual(blobs[0].n, 32)

    def test_static_flag_requires_90_percent_static_pixels(self) -> None:
        mask = np.zeros((40, 40), dtype=bool)
        mask[10:20, 10:20] = True  # 100 pixels
        static = np.zeros((40, 40), dtype=bool)
        static[10:19, 10:20] = True  # 90 pixels => 90% => static=True
        self.assertTrue(ctl_blobs(mask, static=static)[0].static)

        static[18, 10] = False  # 89 pixels => 89% => static=False
        self.assertFalse(ctl_blobs(mask, static=static)[0].static)

    def test_non_multiple_of_4_dimensions(self) -> None:
        mask = np.zeros((17, 23), dtype=bool)
        mask[14:17, 20:23] = True
        blobs = ctl_blobs(mask)
        self.assertEqual(len(blobs), 1)
        self.assertEqual(blobs[0].n, 9)


if __name__ == "__main__":
    unittest.main()
