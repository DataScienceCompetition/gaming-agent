"""Unit tests for perception.frame.scene.Scene."""
from __future__ import annotations

import io
import unittest

from PIL import Image, ImageDraw

from perception.frame.scene import COLOURS, GRID, INK_SHARE, MIN_INK, Scene


def _to_jpeg(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _frame(
    size: tuple[int, int] = (480, 300),
    bg: tuple[int, int, int] = (20, 20, 28),
    rects: list[tuple[tuple[int, int, int, int], tuple[int, int, int]]] | None = None,
) -> Scene:
    img = Image.new("RGB", size, bg)
    draw = ImageDraw.Draw(img)
    for box, colour in rects or []:
        draw.rectangle(box, fill=colour)
    return Scene(_to_jpeg(img))


class TestScene(unittest.TestCase):
    def test_grid_and_bucket_invariants(self) -> None:
        scene = _frame()
        expected = GRID[0] * GRID[1]
        self.assertEqual(len(scene.pixels), expected)
        self.assertEqual(len(scene.buckets), expected)
        self.assertEqual(scene.background, (20 >> 5, 20 >> 5, 28 >> 5))
        for (r, g, b), bucket in zip(scene.pixels[:50], scene.buckets[:50]):
            self.assertEqual(bucket, (r >> 5, g >> 5, b >> 5))

    def test_signature_sums_to_one_and_is_cached(self) -> None:
        scene = _frame(rects=[([50, 50, 120, 120], (0, 200, 0))])
        sig1 = scene.signature()
        sig2 = scene.signature()
        self.assertIs(sig1, sig2)
        self.assertAlmostEqual(sum(sig1.values()), 1.0, places=9)

    def test_distance_properties(self) -> None:
        a = _frame(rects=[([40, 40, 120, 120], (0, 200, 0))])
        b = _frame(rects=[([300, 40, 380, 120], (0, 200, 0))])  # same area, moved
        c = _frame(rects=[([40, 40, 200, 200], (220, 30, 30))])  # different colour/size

        self.assertEqual(a.distance(a), 0.0)
        # Signature is a colour histogram, so translation preserves distance 0.
        self.assertEqual(a.distance(b), 0.0)
        self.assertEqual(a.distance(c), c.distance(a))
        self.assertGreater(a.distance(c), 0.0)
        self.assertLessEqual(a.distance(c), 1.0)

    def test_ink_and_ink_match(self) -> None:
        uniform = _frame()
        self.assertEqual(uniform.ink(), [])
        self.assertEqual(uniform.ink_match(uniform), 0.0)

        menu = _frame(rects=[([100, 80, 260, 160], (220, 220, 30))])
        ink = menu.ink()
        self.assertIs(ink, menu.ink())  # cached
        self.assertGreaterEqual(len(ink), int(MIN_INK * len(menu.buckets)))
        self.assertEqual(menu.ink_match(menu), 1.0)

        # Different frame without the yellow panel should have low match.
        other = _frame(rects=[([320, 180, 440, 260], (0, 180, 220))])
        self.assertLess(other.ink_match(menu), 0.2)

    def test_ink_excludes_common_colours_above_share(self) -> None:
        # Fill ~20% of the frame (> INK_SHARE=0.10) with red; it should not be ink.
        scene = _frame(rects=[([0, 0, 120, 300], (220, 20, 20))])
        red_bucket = (220 >> 5, 20 >> 5, 20 >> 5)
        self.assertGreaterEqual(scene._counts[red_bucket], INK_SHARE * len(scene.buckets))
        for idx in scene.ink():
            self.assertNotEqual(scene.buckets[idx], red_bucket)

    def test_salient_and_colours_are_cached_and_valid(self) -> None:
        scene = _frame(
            rects=[
                ([40, 100, 80, 140], (0, 220, 0)),
                ([380, 100, 430, 150], (0, 200, 220)),
            ]
        )
        sal = scene.salient()
        self.assertIs(sal, scene.salient())
        self.assertIn("salient-big", sal)
        self.assertIn("salient-near", sal)

        cols = scene.colours()
        self.assertIs(cols, scene.colours())
        self.assertLessEqual(set(cols), set(COLOURS))
        self.assertIn("green", cols)
        self.assertIn("cyan", cols)

    def test_player_and_nearest_queries(self) -> None:
        scene = _frame(
            rects=[
                ([48, 120, 96, 168], (0, 220, 0)),
                ([336, 120, 384, 168], (220, 30, 30)),
            ]
        )
        p = scene.player("green", None)
        self.assertLess(p[0], 0.25)
        self.assertAlmostEqual(p[1], 0.48, delta=0.05)
        # Missing colour falls back to previous.
        self.assertEqual(scene.player("purple", (0.2, 0.3)), (0.2, 0.3))
        self.assertEqual(scene.player(None, None), (0.5, 0.5))

        res = scene.nearest("red", p)
        self.assertIsNotNone(res)
        dist, dx, dy = res
        self.assertGreater(dist, 0.4)
        self.assertGreater(dx, 0.4)
        self.assertAlmostEqual(dy, 0.0, delta=0.05)
        self.assertIsNone(scene.nearest("red", p, hole=0.95))
        self.assertIsNone(scene.nearest("purple", p))


if __name__ == "__main__":
    unittest.main()
