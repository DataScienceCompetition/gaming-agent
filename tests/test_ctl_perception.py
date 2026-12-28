"""Unit tests for v40 Cell 10 perception extractors, tracking, actions steering, and model presentation."""
from __future__ import annotations

import io
import unittest

import numpy as np
from PIL import Image, ImageDraw

from actions import dodge, lead, rot_steer, steer
from gga.protocol import Observation
from model import diff_images, format_palette
from perception.frame import (
    Pipeline,
    content_box,
    ctl_view,
    screen_key,
    small_frame,
)
from perception.tracking import (
    Blob,
    CtlState,
    CtlTracker,
    TrackedFrame,
    TrackingPipeline,
    ctl_blobs,
    ctl_color_mask,
    ctl_motion_mask,
    ctl_scene_shift,
    ctl_still,
    extract_palette,
)


def _to_jpeg(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


class TestGameAreaAndView(unittest.TestCase):
    def test_content_box_detects_bordered_game_area(self) -> None:
        img = Image.new("RGB", (400, 300), (20, 20, 20))
        draw = ImageDraw.Draw(img)
        draw.rectangle([80, 50, 320, 250], fill=(0, 120, 220))
        box = content_box(img)
        self.assertIsNotNone(box)
        x0, y0, x1, y1 = box
        self.assertLessEqual(x0, 84)
        self.assertLessEqual(y0, 54)
        self.assertGreaterEqual(x1, 316)
        self.assertGreaterEqual(y1, 246)

    def test_ctl_view_preserves_distinct_pixel(self) -> None:
        img = Image.new("RGB", (512, 512), (10, 10, 10))
        img.putpixel((101, 101), (255, 0, 0))
        view = ctl_view(img)
        self.assertEqual(view.dtype, np.int16)
        self.assertEqual(view.shape, (256, 256, 3))
        self.assertTrue((view[..., 0] > 200).any())


class TestBlobsMasksAndShift(unittest.TestCase):
    def test_ctl_blobs_and_color_mask(self) -> None:
        arr = np.zeros((64, 64, 3), dtype=np.int16)
        arr[10:18, 20:28] = (240, 20, 20)
        mask = ctl_color_mask(arr, "red")
        blobs = ctl_blobs(mask, img=arr)
        self.assertEqual(len(blobs), 1)
        b = blobs[0]
        self.assertIsInstance(b, Blob)
        self.assertEqual(b.n, 64)
        self.assertGreater(b.rgb[0], 200)

    def test_motion_and_still(self) -> None:
        a = np.zeros((32, 32, 3), dtype=np.int16)
        b = a.copy()
        self.assertTrue(ctl_still(a, b))
        b[4:10, 4:10] = 200
        self.assertFalse(ctl_still(a, b))
        self.assertEqual(int(ctl_motion_mask(b, a).sum()), 36)

    def test_scene_shift_detects_scroll(self) -> None:
        rng = np.random.default_rng(7)
        base = rng.integers(0, 255, size=(64, 64, 3), dtype=np.int16)
        shifted = np.roll(base, shift=(5, -3), axis=(1, 0))
        dx, dy, strength = ctl_scene_shift(base, shifted)
        self.assertEqual((dx, dy), (5, -3))
        self.assertGreater(strength, 0.5)


class TestSplitTrackingActionsAndPresentation(unittest.TestCase):
    def test_diff_and_screen_key(self) -> None:
        a = Image.new("RGB", (128, 128), (30, 30, 30))
        b = a.copy()
        self.assertIsNone(diff_images(a, b))
        ImageDraw.Draw(b).rectangle([20, 20, 60, 60], fill=(255, 255, 0))
        d = diff_images(a, b)
        self.assertIsNotNone(d)
        self.assertNotEqual(screen_key(small_frame(a)), screen_key(small_frame(b)))

    def test_tracker_state_steering_and_palette(self) -> None:
        cur = np.zeros((64, 64, 3), dtype=np.int16)
        cur[16:24, 16:24] = (20, 220, 20)
        cur[40:48, 40:48] = (220, 30, 30)
        tracker = CtlTracker()
        tracker.update(cur, t=0.1, cmd="d")
        palette = extract_palette(cur, static=tracker.static_mask())
        tf = TrackedFrame(
            frame=Pipeline().process(Observation(jpeg=_to_jpeg(Image.new("RGB", (64, 64))), width=64, height=64)),
            moves=tracker.moves,
            follow=tracker.follow,
            palette=palette,
        )
        txt = format_palette(tf)
        self.assertIn("background", txt)
        state = CtlState(cur, None, {}, t=0.1, n=0, last=None, tracker=tracker)
        greens = state.color("green")
        reds = state.color("red")
        self.assertEqual(len(greens), 1)
        self.assertEqual(len(reds), 1)
        self.assertIn("d", steer(greens[0], reds[0]))
        self.assertIsInstance(dodge(state, reds, greens[0]), str)
        self.assertIsInstance(lead(state, reds[0], greens[0]), tuple)
        self.assertIsInstance(rot_steer(greens[0], (1, 0), reds[0]), str)
        walkable = [[True, True, True], [False, True, False], [True, True, True]]
        path = state.bfs(walkable, (0, 0), (2, 2))
        self.assertEqual(path[0], (0, 0))
        self.assertEqual(path[-1], (2, 2))

    def test_pipeline_populates_ctl_fields(self) -> None:
        img = Image.new("RGB", (160, 120), (10, 10, 10))
        ImageDraw.Draw(img).rectangle([40, 40, 60, 60], fill=(0, 255, 0))
        obs = Observation(
            game_id="test",
            step_index=1,
            jpeg=_to_jpeg(img),
            width=160,
            height=120,
        )
        pipe = Pipeline()
        tracker_pipe = TrackingPipeline()
        pf = pipe.process(obs)
        tf = tracker_pipe.process(pf, t=0.1)
        self.assertIsNotNone(pf.ctl_vnow)
        self.assertIsNotNone(pf.screen_key)
        self.assertIs(tf.frame, pf)
        self.assertIsNotNone(tf.ctl_state)


if __name__ == "__main__":
    unittest.main()
