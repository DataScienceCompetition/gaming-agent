"""Unit tests for perception.tracking.ctl_state.CtlState (covers code-debt API)."""
from __future__ import annotations

import math
import unittest

import numpy as np

from gga.schemas import Blob
from perception.tracking.ctl_state import CtlState
from perception.tracking.tracker import CtlTracker


def _make_canvas(h: int = 100, w: int = 100, bg: tuple[int, int, int] = (10, 10, 10)) -> np.ndarray:
    return np.full((h, w, 3), bg, dtype=np.int16)


class TestCtlStateFindMovingColor(unittest.TestCase):
    def test_find_matches_rgb_within_tol_and_respects_min_n(self) -> None:
        cur = _make_canvas()
        cur[10:20, 20:30] = (200, 50, 50)
        cur[60:62, 60:62] = (190, 55, 45)  # within tol=30, n=4
        s = CtlState(cur, None)

        all_found = s.find((200, 50, 50), tol=30)
        self.assertEqual([b.n for b in all_found], [100, 4])
        # Returning a shallow copy prevents caller mutation from poisoning cache.
        all_found.clear()
        self.assertEqual(len(s.find((200, 50, 50), tol=30)), 2)

        big_only = s.find((200, 50, 50), tol=30, min_n=10)
        self.assertEqual([b.n for b in big_only], [100])
        self.assertIn(("find", (200, 50, 50), 30), s.seen)

    def test_moving_returns_empty_without_matching_prev(self) -> None:
        cur = _make_canvas()
        self.assertEqual(CtlState(cur, None).moving(), [])
        self.assertEqual(CtlState(cur, _make_canvas(50, 50)).moving(), [])

    def test_moving_detects_changed_blobs(self) -> None:
        prev = _make_canvas()
        prev[10:20, 10:20] = (0, 200, 0)
        cur = _make_canvas()
        cur[10:20, 30:40] = (0, 200, 0)
        s = CtlState(cur, prev)
        blobs = s.moving(tol=25, min_n=5)
        self.assertEqual(len(blobs), 2)
        self.assertIn(("moving", 25), s.seen)

    def test_color_is_case_insensitive_and_cached(self) -> None:
        cur = _make_canvas()
        cur[20:30, 20:30] = (20, 220, 40)
        s = CtlState(cur, None)
        greens = s.color(" Green ")
        self.assertEqual(len(greens), 1)
        self.assertEqual(greens[0].n, 100)
        self.assertIn(("color", "green"), s.seen)

    def test_seen_dict_capped_at_12_entries(self) -> None:
        cur = _make_canvas()
        s = CtlState(cur, None)
        for i in range(20):
            s.find((i * 10, 0, 0), tol=1)
        self.assertEqual(len(s.seen), 12)


class TestCtlStateGeometryAndQueries(unittest.TestCase):
    def test_dist_accepts_blobs_and_tuples(self) -> None:
        s = CtlState(_make_canvas(), None)
        a = Blob(100, 200, 10, 10, 5, 95, 195, 105, 205, 0, 0, 0)
        b = Blob(400, 600, 10, 10, 5, 395, 595, 405, 605, 0, 0, 0)
        self.assertAlmostEqual(s.dist(a, b), 500.0)
        self.assertAlmostEqual(s.dist(a, (400, 600)), 500.0)
        self.assertAlmostEqual(s.dist((0, 0), (3, 4)), math.hypot(3, 4))

    def test_nearest_returns_closest_blob_or_none(self) -> None:
        s = CtlState(_make_canvas(), None)
        b1 = Blob(100, 100, 10, 10, 5, 95, 95, 105, 105, 0, 0, 0)
        b2 = Blob(500, 500, 10, 10, 5, 495, 495, 505, 505, 0, 0, 0)
        self.assertIsNone(s.nearest([], 0, 0))
        self.assertIsNone(s.nearest([None, (1, 2)], 0, 0))
        self.assertIs(s.nearest([b1, b2], 480, 490), b2)
        self.assertIs(s.nearest([b1, b2], (90, 90)), b1)
        self.assertIs(s.nearest([b1, b2], b2), b2)

    def test_pixel_samples_and_clamps_to_bounds(self) -> None:
        cur = _make_canvas(100, 100, bg=(5, 10, 15))
        cur[50, 25] = (111, 222, 33)
        s = CtlState(cur, None)
        self.assertEqual(s.pixel(250, 500), (111, 222, 33))
        self.assertEqual(s.pixel(-500, -500), (5, 10, 15))
        self.assertEqual(s.pixel(5000, 5000), (5, 10, 15))

    def test_box_returns_mean_rgb_and_moved_fraction(self) -> None:
        prev = _make_canvas(100, 100, bg=(0, 0, 0))
        cur = _make_canvas(100, 100, bg=(0, 0, 0))
        cur[0:50, 0:50] = (100, 150, 200)
        s = CtlState(cur, prev)
        r, g, b, mv = s.box(0, 0, 500, 500)
        # box(0, 0, 500, 500) is inclusive of the end cell (+1), so [0:51, 0:51]
        # includes one border row/col of background (0, 0, 0): 50^2/51^2 * RGB.
        self.assertEqual((r, g, b), (96, 144, 192))
        self.assertGreater(mv, 0.9)
        # Reversed coordinates work identically.
        self.assertEqual(s.box(500, 500, 0, 0), (r, g, b, mv))
        # Without prev, moved_frac is 0.0.
        self.assertEqual(CtlState(cur, None).box(0, 0, 500, 500)[3], 0.0)

    def test_row_x_finds_rgb_and_colour_name_or_none(self) -> None:
        cur = _make_canvas(100, 100, bg=(10, 10, 10))
        cur[48:52, 70:80] = (230, 30, 30)
        s = CtlState(cur, None)
        x_rgb = s.row_x(500, (230, 30, 30), tol=20, band=30)
        x_name = s.row_x(500, "red", band=30)
        self.assertIsNotNone(x_rgb)
        self.assertEqual(x_rgb, x_name)
        self.assertAlmostEqual(x_rgb, 750, delta=10)
        # Fewer than 2 matching pixels returns None.
        self.assertIsNone(s.row_x(100, "red", band=20))
        cur[10, 10] = (230, 30, 30)  # single pixel only
        self.assertIsNone(CtlState(cur, None).row_x(100, "red", band=20))

    def test_grid_samples_clamped_dimensions(self) -> None:
        cur = _make_canvas(100, 100, bg=(10, 10, 10))
        cur[0:50, 0:50] = (255, 0, 0)
        cur[50:100, 50:100] = (0, 0, 255)
        s = CtlState(cur, None)
        g = s.grid(0, 0, 1000, 1000, 2, 2)
        self.assertEqual(g[0][0], (255, 0, 0))
        self.assertEqual(g[1][1], (0, 0, 255))
        self.assertEqual(g[0][1], (10, 10, 10))
        # Dimensions are clamped to [1, 24].
        big = s.grid(0, 0, 1000, 1000, 40, 0)
        self.assertEqual(len(big), 24)
        self.assertEqual(len(big[0]), 1)


class TestCtlStateBfsAndTracker(unittest.TestCase):
    def test_bfs_shortest_path_and_edge_cases(self) -> None:
        s = CtlState(_make_canvas(), None)
        self.assertEqual(s.bfs([], (0, 0), (1, 1)), [])
        self.assertEqual(s.bfs([[]], (0, 0), (0, 0)), [])
        grid = [
            [True, False, True],
            [True, False, True],
            [True, True, True],
        ]
        self.assertEqual(s.bfs(grid, (0, 0), (0, 0)), [(0, 0)])
        self.assertEqual(s.bfs(grid, (-1, 0), (0, 0)), [])
        self.assertEqual(s.bfs(grid, (0, 0), (5, 5)), [])
        path = s.bfs(grid, (0, 0), (0, 2))
        self.assertEqual(path, [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2)])

    def test_bfs_can_step_onto_blocked_goal_and_returns_empty_if_unreachable(self) -> None:
        s = CtlState(_make_canvas(), None)
        grid = [
            [True, False],
            [False, False],
        ]
        self.assertEqual(s.bfs(grid, (0, 0), (0, 1)), [(0, 0), (0, 1)])
        self.assertEqual(s.bfs(grid, (0, 0), (1, 1)), [])

    def test_me_and_vel_without_tracker_or_mismatched_view(self) -> None:
        cur = _make_canvas()
        s_no_tracker = CtlState(cur, None)
        self.assertIsNone(s_no_tracker.me())
        self.assertEqual(s_no_tracker.vel((100, 100)), (0.0, 0.0))

        # Tracker pointing to a different array is ignored.
        tr = CtlTracker()
        tr.update(_make_canvas(), t=0.1)
        s_mismatch = CtlState(cur, None, tracker=tr)
        self.assertIsNone(s_mismatch._tracker)
        self.assertEqual(s_mismatch.shift, (0, 0))
        self.assertEqual(s_mismatch.vel(None), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
