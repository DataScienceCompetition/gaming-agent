"""Verbatim-port regression tests for the v40 perception.

Pins the constants and edge-case behaviour of the notebook's
``o1_perception.py`` (cell 12) as ported into ``perception/`` and
``actions/``. Differentially checked against the notebook verbatim on a
65-frame corpus plus colour/direction sweeps; these tests lock the
behaviour in-repo without depending on the notebook file.
"""
import unittest

from actions.input_state import AXIS_SHARE, TOUCH, direction_keys
from perception import (
    CENTRE_HOLE,
    COLOURS,
    GRID,
    INK_SHARE,
    MIN_INK,
    PLAYER_HOLE,
    RARE_SHARE,
    ImageTransformConfig,
    Scene,
    apply_transforms,
    colour_name,
)

from tests.perception.scene_harness import scene_from_jpeg, synthetic_jpeg

KEYS = ("left", "right", "up", "down")


class TestVerbatimConstants(unittest.TestCase):
    def test_grid_and_thresholds(self) -> None:
        self.assertEqual(GRID, (96, 60))
        self.assertEqual(RARE_SHARE, 0.04)
        self.assertEqual(CENTRE_HOLE, 0.06)
        self.assertEqual(INK_SHARE, 0.10)
        self.assertEqual(MIN_INK, 0.01)
        self.assertEqual(PLAYER_HOLE, 0.06)
        self.assertEqual(
            COLOURS,
            ("red", "orange", "yellow", "green", "cyan", "blue",
             "purple", "pink", "white", "black"),
        )
        self.assertEqual(TOUCH, 0.025)
        self.assertEqual(AXIS_SHARE, 0.4)


class TestIdentityTransforms(unittest.TestCase):
    def test_default_config_returns_input_bytes_unchanged(self) -> None:
        # The notebook feeds Scene the raw frame; the default pipeline
        # path must too (no lossy JPEG re-encode in between).
        raw = synthetic_jpeg()
        self.assertIs(apply_transforms(raw, ImageTransformConfig()), raw)

    def test_default_pipeline_path_matches_raw_scene(self) -> None:
        raw = synthetic_jpeg()
        via_pipeline = scene_from_jpeg(raw)
        direct = Scene(raw)
        self.assertEqual(via_pipeline.pixels, direct.pixels)
        self.assertEqual(via_pipeline.signature(), direct.signature())

    def test_non_identity_config_still_transforms(self) -> None:
        raw = synthetic_jpeg()
        out = apply_transforms(raw, ImageTransformConfig(grayscale=True))
        self.assertNotEqual(out, raw)


class TestColourName(unittest.TestCase):
    def test_primary_colours(self) -> None:
        self.assertEqual(colour_name(230, 30, 30), "red")
        self.assertEqual(colour_name(240, 140, 20), "orange")
        self.assertEqual(colour_name(240, 220, 30), "yellow")
        self.assertEqual(colour_name(20, 200, 40), "green")
        self.assertEqual(colour_name(20, 200, 200), "cyan")
        self.assertEqual(colour_name(30, 60, 230), "blue")
        self.assertEqual(colour_name(150, 40, 200), "purple")
        self.assertEqual(colour_name(240, 120, 200), "pink")

    def test_extremes_and_unsaturated(self) -> None:
        self.assertEqual(colour_name(10, 10, 10), "black")       # v < 0.16
        self.assertEqual(colour_name(250, 250, 250), "white")   # s < 0.18, v > 0.85
        self.assertIsNone(colour_name(128, 128, 128))            # mid-grey
        self.assertIsNone(colour_name(200, 190, 180))           # low saturation
        self.assertIsNone(colour_name(100, 90, 80))             # low saturation/value


class TestDirectionKeys(unittest.TestCase):
    def test_cardinal_and_deadzone(self) -> None:
        self.assertEqual(direction_keys(1.0, 0.0, KEYS), ["right"])
        self.assertEqual(direction_keys(-1.0, 0.0, KEYS), ["left"])
        self.assertEqual(direction_keys(0.0, 1.0, KEYS), ["down"])
        self.assertEqual(direction_keys(0.0, -1.0, KEYS), ["up"])
        self.assertEqual(direction_keys(0.0, 0.0, KEYS), [])
        self.assertEqual(direction_keys(0.024, 0.0, KEYS), [])  # below TOUCH
        self.assertEqual(direction_keys(0.025, 0.0, KEYS), ["right"])

    def test_diagonal_requires_axis_share(self) -> None:
        # Axes are normalised, then compared against AXIS_SHARE * length,
        # so the diagonal threshold depends on magnitude (verbatim quirk).
        self.assertEqual(direction_keys(1.0, 1.0, KEYS), ["right", "down"])
        self.assertEqual(direction_keys(0.5, 0.5, KEYS), ["right", "down"])
        self.assertEqual(direction_keys(1.0, 0.4, KEYS), ["right"])
        self.assertEqual(direction_keys(1.0, 0.3, KEYS), ["right"])


class TestSceneIdentity(unittest.TestCase):
    def test_uniform_frame_has_no_ink_or_salient(self) -> None:
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (640, 640), (24, 24, 32)).save(buf, format="JPEG", quality=95)
        scene = Scene(buf.getvalue())
        self.assertEqual(scene.ink(), [])
        self.assertEqual(scene.salient(), {})
        self.assertEqual(scene.ink_match(scene), 0.0)  # below MIN_INK

    def test_self_match_and_distance(self) -> None:
        scene = scene_from_jpeg(synthetic_jpeg())
        self.assertEqual(scene.distance(scene), 0.0)
        self.assertEqual(scene.ink_match(scene), 1.0)
        self.assertIn("salient-big", scene.salient())

    def test_player_falls_back_to_previous_when_colour_absent(self) -> None:
        scene = scene_from_jpeg(synthetic_jpeg())
        self.assertEqual(scene.player("purple", (0.3, 0.4)), (0.3, 0.4))
        self.assertEqual(scene.player("purple", None), (0.5, 0.5))


if __name__ == "__main__":
    unittest.main()
