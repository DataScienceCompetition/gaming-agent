"""Unit tests for perception.frame.extractors.blobs."""
from __future__ import annotations

import unittest
from collections import Counter

from perception.frame.extractors.blobs import _blobs, extract_salient


class TestFrameBlobs(unittest.TestCase):
    def test_blobs_empty_grid(self) -> None:
        self.assertEqual(_blobs([False] * 12, 4, 3), [])

    def test_blobs_4_connected_does_not_merge_diagonals(self) -> None:
        wanted = [
            True, False, False,
            False, True, False,
            False, False, True,
        ]
        blobs = _blobs(wanted, 3, 3)
        self.assertEqual(len(blobs), 3)
        for size, _, _ in blobs:
            self.assertEqual(size, 1)

    def test_blobs_computes_exact_centroid(self) -> None:
        # 4x2 grid: blob occupies (0,0), (1,0), (0,1)
        wanted = [
            True, True, False, False,
            True, False, False, False,
        ]
        blobs = _blobs(wanted, 4, 2)
        self.assertEqual(len(blobs), 1)
        size, cx, cy = blobs[0]
        self.assertEqual(size, 3)
        self.assertAlmostEqual(cx, (0.5 + 1.5 + 0.5) / 3 / 4)
        self.assertAlmostEqual(cy, (0.5 + 0.5 + 1.5) / 3 / 2)

    def test_extract_salient_uniform_returns_empty(self) -> None:
        buckets = [(0, 0, 0)] * 100
        counts = Counter(buckets)
        self.assertEqual(extract_salient(buckets, counts, 10, 10, 0.04, 0.06), {})

    def test_extract_salient_big_and_near_with_centre_hole(self) -> None:
        cols, rows = 20, 20
        bg = (0, 0, 0)
        b_centre = (1, 0, 0)
        b_near = (2, 0, 0)
        b_big = (3, 0, 0)
        buckets = [bg] * (cols * rows)
        # Rare blob right at centre (inside centre_hole=0.1)
        buckets[10 * cols + 10] = b_centre
        # Smaller rare blob just outside centre_hole at x=12, y=10 (dist ~0.125)
        buckets[10 * cols + 12] = b_near
        buckets[10 * cols + 13] = b_near
        # Larger rare blob far away in top-left corner (4 cells)
        for y in (0, 1):
            for x in (0, 1):
                buckets[y * cols + x] = b_big
        counts = Counter(buckets)
        out = extract_salient(buckets, counts, cols, rows, rare_share=0.04, centre_hole=0.10)
        self.assertIn("salient-big", out)
        self.assertIn("salient-near", out)
        # salient-big is the 4-cell corner blob
        self.assertAlmostEqual(out["salient-big"][0], 1.0 / cols)
        self.assertAlmostEqual(out["salient-big"][1], 1.0 / rows)
        # salient-near skips centre blob inside hole and picks b_near
        self.assertAlmostEqual(out["salient-near"][0], 13.0 / cols)
        self.assertAlmostEqual(out["salient-near"][1], 10.5 / rows)

    def test_extract_salient_omits_near_when_only_centre_blob_exists(self) -> None:
        cols, rows = 20, 20
        buckets = [(0, 0, 0)] * (cols * rows)
        buckets[10 * cols + 10] = (5, 5, 5)
        counts = Counter(buckets)
        out = extract_salient(buckets, counts, cols, rows, rare_share=0.04, centre_hole=0.20)
        self.assertIn("salient-big", out)
        self.assertNotIn("salient-near", out)


if __name__ == "__main__":
    unittest.main()
