"""Smoke test: the P1-3 harness builds a Scene from a frame, end to end.

Asserts the Scene *shape* and that it reflects the image content (a green
square on the left, a cyan square on the right), so a dummy/constant
Scene could not pass. No model, actions, or loop involved.
"""
import unittest

from perception import COLOURS, GRID, Scene

from tests.perception.scene_harness import scene_from_jpeg, synthetic_jpeg


class TestSceneHarnessSmoke(unittest.TestCase):
    def test_scene_from_synthetic_frame(self) -> None:
        scene = scene_from_jpeg(synthetic_jpeg())

        # Shape: one cell per GRID position, bucketed the same way.
        self.assertIsInstance(scene, Scene)
        self.assertEqual(len(scene.pixels), GRID[0] * GRID[1])
        self.assertEqual(len(scene.buckets), GRID[0] * GRID[1])
        self.assertEqual(len(scene.background), 3)
        self.assertTrue(all(0 <= v <= 7 for v in scene.background))

        # Content: only known colour names, all coordinates in [0, 1].
        colours = scene.colours()
        self.assertLessEqual(set(colours), set(COLOURS))
        for cells in colours.values():
            for x, y in cells:
                self.assertTrue(0.0 <= x <= 1.0)
                self.assertTrue(0.0 <= y <= 1.0)

        # The squares are where the frame put them.
        green, cyan = colours["green"], colours["cyan"]
        self.assertTrue(green and cyan)
        self.assertLess(sum(x for x, _ in green) / len(green), 0.3)
        self.assertGreater(sum(x for x, _ in cyan) / len(cyan), 0.7)

        # Downstream queries work: player near the green square, cyan to its right.
        player = scene.player("green", None)
        self.assertLess(player[0], 0.3)
        nearest = scene.nearest("cyan", player)
        self.assertIsNotNone(nearest)
        distance, dx, dy = nearest
        self.assertGreater(distance, 0.3)
        self.assertGreater(dx, 0.0)

        # Signatures: a frame matches itself, a different frame does not.
        # (Signature is a colour histogram, so merely swapping the squares
        # gives distance 0.0; a change in square size changes the counts.)
        self.assertAlmostEqual(sum(scene.signature().values()), 1.0)
        self.assertEqual(scene.distance(scene), 0.0)
        swapped = scene_from_jpeg(synthetic_jpeg(green_at=(0.8, 0.5), cyan_at=(0.2, 0.5)))
        self.assertEqual(scene.distance(swapped), 0.0)
        other = scene_from_jpeg(synthetic_jpeg(square=48))
        self.assertGreater(scene.distance(other), 0.0)


if __name__ == "__main__":
    unittest.main()
