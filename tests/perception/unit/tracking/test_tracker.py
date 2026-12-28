"""Unit tests for perception.tracking.tracker (CtlTracker & helpers)."""
from __future__ import annotations

import math
import unittest

import numpy as np

from gga.schemas import Blob
from perception.tracking.tracker import (
    CTL_STATIC_S,
    CtlTracker,
    _key_events,
    _near_rgb,
    _responses,
    _sprite,
    _worldly,
    ctl_keys_dir,
)


def _frame_with_player(
    px: int,
    py: int,
    size: int = 8,
    hw: int = 128,
    bg: tuple[int, int, int] = (15, 15, 25),
    colour: tuple[int, int, int] = (20, 220, 40),
) -> np.ndarray:
    arr = np.full((hw, hw, 3), bg, dtype=np.int16)
    arr[py : py + size, px : px + size] = colour
    return arr


class TestTrackerHelpers(unittest.TestCase):
    def test_ctl_keys_dir_cardinal_diagonal_and_noop(self) -> None:
        self.assertIsNone(ctl_keys_dir(None))
        self.assertIsNone(ctl_keys_dir(""))
        self.assertIsNone(ctl_keys_dir("space enter"))
        self.assertIsNone(ctl_keys_dir("a d"))  # opposite keys cancel
        self.assertEqual(ctl_keys_dir("d"), (1.0, 0.0))
        self.assertEqual(ctl_keys_dir("ArrowLeft"), (-1.0, 0.0))
        self.assertEqual(ctl_keys_dir("W+D"), (1 / math.sqrt(2), -1 / math.sqrt(2)))
        self.assertEqual(ctl_keys_dir("down;right"), (1 / math.sqrt(2), 1 / math.sqrt(2)))

    def test_near_rgb_and_sprite(self) -> None:
        self.assertTrue(_near_rgb((100, 100, 100), (148, 100, 52), tol=48))
        self.assertFalse(_near_rgb((100, 100, 100), (149, 100, 100), tol=48))
        self.assertTrue(_sprite(Blob(100, 100, 40, 40, 10, 80, 80, 120, 120, 0, 0, 0)))
        self.assertFalse(_sprite(Blob(100, 100, 200, 20, 10, 0, 90, 200, 110, 0, 0, 0)))  # bar
        self.assertFalse(_sprite(Blob(100, 100, 200, 200, 10, 0, 0, 200, 200, 0, 0, 0)))  # too big

    def test_key_events_responses_and_worldly(self) -> None:
        hist = [
            (1.0, 0.0, 5.0, 0.0, 0.0, 0.0, False),
            (1.0, 0.0, 5.0, 0.0, 1.0, 0.0, False),
            (0.0, 1.0, 0.0, 6.0, 1.0, 0.0, False),
            (-1.0, 0.0, -5.0, 0.0, 0.0, 1.0, False),
        ]
        self.assertEqual(_key_events(hist), 2)
        self.assertEqual(_responses(hist), 2)
        self.assertFalse(_worldly(hist))

        shared_hist = [(1.0, 0.0, 5.0, 0.0, 0.0, 0.0, True)] * 4
        self.assertTrue(_worldly(shared_hist))

    def test_fit_detects_lag0_and_lag1_correlation(self) -> None:
        # Lag-1: displacement (dx, dy) follows previous command (u_prev)
        h = []
        cmds = [(1.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.0, 1.0), (-1.0, 0.0), (-1.0, 0.0)]
        prev = (0.0, 0.0)
        for u in cmds:
            h.append((u[0], u[1], prev[0] * 10.0, prev[1] * 10.0, prev[0], prev[1], False))
            prev = u
        r, gain = CtlTracker._fit(h)
        self.assertGreater(r, 0.9)
        self.assertGreater(gain, 5.0)


class TestCtlTracker(unittest.TestCase):
    def test_update_with_none_is_noop_and_shape_change_resets(self) -> None:
        tr = CtlTracker()
        tr.update(None, t=0.1, cmd="d")
        self.assertIsNone(tr.view)
        self.assertEqual(tr.moves, 0)

        tr.update(_frame_with_player(20, 20, hw=64), t=0.1, cmd="d")
        self.assertEqual(tr.moves, 1)
        tr.update(_frame_with_player(20, 20, hw=80), t=0.2, cmd="d")
        # Reset happened before applying the new frame, so moves == 1 again.
        self.assertEqual(tr.moves, 1)
        self.assertEqual(tr.view.shape, (80, 80, 3))

    def test_static_mask_marks_unchanged_pixels_after_threshold(self) -> None:
        tr = CtlTracker()
        self.assertIsNone(tr.static_mask())
        base = _frame_with_player(10, 10, hw=64)
        tr.update(base, t=0.0)
        self.assertFalse(tr.static_mask().any())
        tr.update(base.copy(), t=CTL_STATIC_S)
        self.assertTrue(tr.static_mask().all())

        changed = base.copy()
        changed[0:4, 0:4] = (255, 0, 0)
        tr.update(changed, t=CTL_STATIC_S + 0.1)
        self.assertFalse(tr.static_mask()[0:4, 0:4].any())
        self.assertTrue(tr.static_mask()[20:30, 20:30].all())

    def test_identifies_player_after_responsive_command_sequence(self) -> None:
        tr = CtlTracker()
        x, y = 40, 40
        sequence = [
            ("d", 3, 0),
            ("d", 3, 0),
            ("d", 3, 0),
            ("s", 0, 3),
            ("s", 0, 3),
            ("s", 0, 3),
            ("a", -3, 0),
            ("a", -3, 0),
            ("w", 0, -3),
            ("w", 0, -3),
            ("d", 3, 0),
            ("d", 3, 0),
        ]
        t = 0.0
        tr.update(_frame_with_player(x, y), t=t, cmd=None)
        for cmd, dx, dy in sequence:
            t += 0.1
            x += dx
            y += dy
            tr.update(_frame_with_player(x, y), t=t, cmd=cmd)

        me = tr.me()
        self.assertIsNotNone(me)
        self.assertIsNotNone(tr.prior)
        # Subsequent call at same timestamp uses cache.
        self.assertIs(tr.me_track(), tr.me_track())
        vx, vy = tr.vel_of(me.x, me.y, me.rgb)
        self.assertGreater(vx, 0.0)
        # EMA velocity retains a smaller decaying vertical component from the prior 'w' steps.
        self.assertLess(abs(vy), vx)

    def test_scene_change_clears_tracks_and_follow_flags(self) -> None:
        tr = CtlTracker()
        tr.update(_frame_with_player(20, 20), t=0.1, cmd="d")
        self.assertTrue(tr.tracks)
        tr.follow = True
        tr.follow_known = True
        tr.update(_frame_with_player(60, 60), t=0.2, cmd=None, scene_change=True)
        self.assertFalse(tr.follow)
        self.assertFalse(tr.follow_known)
        self.assertEqual(len(tr.ghist), 0)

    def test_vel_of_filters_stale_and_wrong_rgb(self) -> None:
        tr = CtlTracker()
        tr.update(_frame_with_player(20, 20), t=0.0)
        tr.update(_frame_with_player(24, 20), t=0.1)
        b = tr.tracks[0]["blob"]
        self.assertEqual(tr.vel_of(b.x, b.y, rgb=(0, 0, 255)), (0.0, 0.0))
        tr.t = 1.0  # > 0.4s stale
        self.assertEqual(tr.vel_of(b.x, b.y, rgb=b.rgb), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
