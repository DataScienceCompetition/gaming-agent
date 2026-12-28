"""Unit tests for perception.frame.extractors.positions."""
from __future__ import annotations

import unittest

from perception.frame.extractors.positions import nearest_cell, track_player


class TestTrackPlayer(unittest.TestCase):
    def test_returns_anchor_when_colour_none_or_missing(self) -> None:
        colours = {"red": [(0.2, 0.2)]}
        self.assertEqual(track_player(colours, None, None), (0.5, 0.5))
        self.assertEqual(track_player(colours, None, (0.3, 0.7)), (0.3, 0.7))
        self.assertEqual(track_player(colours, "green", None), (0.5, 0.5))
        self.assertEqual(track_player(colours, "green", (0.1, 0.9)), (0.1, 0.9))

    def test_picks_cluster_nearest_previous_and_averages_local_group(self) -> None:
        colours = {
            "green": [
                (0.20, 0.50),
                (0.22, 0.52),  # within (0.04, 0.06) of (0.20, 0.50)
                (0.80, 0.50),  # distant decoy of same colour
            ]
        }
        px, py = track_player(colours, "green", (0.21, 0.50))
        self.assertAlmostEqual(px, 0.21)
        self.assertAlmostEqual(py, 0.51)

        # With anchor near the right decoy, picks the decoy instead.
        px2, py2 = track_player(colours, "green", (0.78, 0.50))
        self.assertAlmostEqual(px2, 0.80)
        self.assertAlmostEqual(py2, 0.50)

    def test_defaults_anchor_to_centre_when_previous_is_none(self) -> None:
        colours = {"cyan": [(0.1, 0.1), (0.52, 0.50)]}
        self.assertEqual(track_player(colours, "cyan", None), (0.52, 0.50))


class TestNearestCell(unittest.TestCase):
    def test_returns_none_for_empty_or_none(self) -> None:
        self.assertIsNone(nearest_cell(None, (0.5, 0.5)))
        self.assertIsNone(nearest_cell([], (0.5, 0.5)))

    def test_returns_exact_distance_and_delta(self) -> None:
        cells = [(0.8, 0.9), (0.5, 0.5)]
        res = nearest_cell(cells, (0.2, 0.5))
        self.assertIsNotNone(res)
        dist, dx, dy = res
        self.assertAlmostEqual(dist, 0.3)
        self.assertAlmostEqual(dx, 0.3)
        self.assertAlmostEqual(dy, 0.0)

    def test_hole_excludes_cells_strictly_closer_than_radius(self) -> None:
        cells = [(0.51, 0.50), (0.80, 0.50)]
        res = nearest_cell(cells, (0.50, 0.50), hole=0.10)
        self.assertIsNotNone(res)
        dist, dx, dy = res
        self.assertAlmostEqual(dist, 0.30)
        self.assertAlmostEqual(dx, 0.30)
        self.assertAlmostEqual(dy, 0.0)

    def test_returns_none_when_all_cells_inside_hole(self) -> None:
        self.assertIsNone(nearest_cell([(0.51, 0.51)], (0.5, 0.5), hole=0.05))


if __name__ == "__main__":
    unittest.main()
