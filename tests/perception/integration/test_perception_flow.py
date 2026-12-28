"""Integration tests: end-to-end perception flow (frame -> tracking -> CtlState/Palette).

Unlike unit tests (which isolate individual extractors and classes), these tests
exercise the real hand-off across `perception.frame` and `perception.tracking`
using realistic synthetic JPEG sequences.
"""
from __future__ import annotations

import io
import unittest

from PIL import Image, ImageDraw

from perception import (
    ImageTransformConfig,
    Scene,
    apply_transforms,
    content_box,
    ctl_view,
    extract_palette,
    screen_key,
    small_frame,
)
from perception.tracking import CtlState, CtlTracker


def _render_frame(
    player_xy: tuple[int, int],
    enemy_xy: tuple[int, int],
    *,
    border: bool = True,
    size: tuple[int, int] = (400, 300),
) -> bytes:
    bg = (10, 10, 10) if border else (18, 22, 34)
    img = Image.new("RGB", size, bg)
    draw = ImageDraw.Draw(img)
    if border:
        draw.rectangle([50, 40, 350, 260], fill=(18, 22, 34))
    px, py = player_xy
    ex, ey = enemy_xy
    draw.rectangle([px, py, px + 24, py + 24], fill=(20, 220, 40))
    draw.rectangle([ex, ey, ex + 24, ey + 24], fill=(220, 30, 30))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


class TestPerceptionEndToEndFlow(unittest.TestCase):
    def test_multi_step_frame_to_tracking_and_state_queries(self) -> None:
        cfg = ImageTransformConfig()
        tracker = CtlTracker()
        prev_view = None
        mem: dict = {}

        steps = [
            ((120, 140), (260, 140), None),
            ((132, 140), (254, 140), "d"),
            ((144, 140), (248, 140), "d"),
            ((156, 140), (242, 140), "d"),
            ((156, 152), (236, 140), "s"),
            ((156, 164), (230, 140), "s"),
            ((156, 176), (224, 140), "s"),
            ((144, 176), (218, 140), "a"),
            ((132, 176), (212, 140), "a"),
            ((132, 164), (206, 140), "w"),
            ((132, 152), (200, 140), "w"),
            ((144, 152), (194, 140), "d"),
        ]

        keys = set()
        last_state = None
        last_palette = None
        last_scene = None
        for idx, (player_xy, enemy_xy, cmd) in enumerate(steps):
            raw = _render_frame(player_xy, enemy_xy)
            transformed = apply_transforms(raw, cfg)
            self.assertIs(transformed, raw)

            scene = Scene(transformed)
            img = Image.open(io.BytesIO(transformed)).convert("RGB")
            box = content_box(img)
            self.assertIsNotNone(box)
            fbox = tuple(int(round(v)) for v in box)
            view = ctl_view(img, fbox=fbox)
            keys.add(screen_key(small_frame(img)))

            t = idx * 0.1
            tracker.update(view, t=t, cmd=cmd)
            last_state = CtlState(view, prev_view, mem=mem, t=t, n=idx, tracker=tracker)
            last_palette = extract_palette(view, prev=prev_view, static=tracker.static_mask())
            prev_view = view
            last_scene = scene

        # Frames differed across steps, producing distinct fingerprints.
        self.assertGreater(len(keys), 1)
        assert last_state is not None and last_palette is not None and last_scene is not None

        # Scene and CtlState agree on player/enemy presence.
        self.assertIn("green", last_scene.colours())
        self.assertIn("red", last_scene.colours())
        greens = last_state.color("green")
        reds = last_state.color("red")
        self.assertEqual(len(greens), 1)
        self.assertEqual(len(reds), 1)
        self.assertGreater(last_state.dist(greens[0], reds[0]), 50.0)

        # Palette captures background, both colour groups, and motion.
        self.assertIsNotNone(last_palette.background)
        self.assertGreaterEqual(len(last_palette.colours), 2)
        self.assertTrue(last_palette.has_motion)
        self.assertTrue(last_palette.moving)

        # Tracker locks onto the player after responsive movement.
        self.assertIsNotNone(last_state.me())
        self.assertGreater(last_state.vel(last_state.me())[0], 0.0)


if __name__ == "__main__":
    unittest.main()
