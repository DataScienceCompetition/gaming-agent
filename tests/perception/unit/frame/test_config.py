"""Unit tests for perception.frame.config.ImageTransformConfig."""
from __future__ import annotations

import unittest

from perception.frame.config import ImageTransformConfig


class TestImageTransformConfig(unittest.TestCase):
    def test_defaults_match_identity_contract(self) -> None:
        cfg = ImageTransformConfig()
        self.assertEqual(cfg.crop_top, 0.0)
        self.assertEqual(cfg.crop_bottom, 0.0)
        self.assertEqual(cfg.crop_left, 0.0)
        self.assertEqual(cfg.crop_right, 0.0)
        self.assertEqual(cfg.contrast, 1.0)
        self.assertFalse(cfg.grayscale)
        self.assertEqual(cfg.quantize_colors, 0)
        self.assertTrue(cfg.auto_crop)
        self.assertTrue(cfg.ctl_enabled)

    def test_to_dict_and_from_dict_roundtrip(self) -> None:
        original = ImageTransformConfig(
            crop_top=0.1,
            crop_bottom=0.05,
            crop_left=0.02,
            crop_right=0.03,
            contrast=1.5,
            grayscale=True,
            quantize_colors=16,
            auto_crop=False,
            ctl_enabled=False,
        )
        data = original.to_dict()
        restored = ImageTransformConfig.from_dict(data)
        self.assertEqual(restored, original)
        self.assertIsNot(restored, original)

    def test_from_dict_ignores_unknown_keys(self) -> None:
        cfg = ImageTransformConfig.from_dict(
            {"grayscale": True, "contrast": 2.0, "unknown_future_flag": 123}
        )
        self.assertTrue(cfg.grayscale)
        self.assertEqual(cfg.contrast, 2.0)
        self.assertEqual(cfg.crop_top, 0.0)
        self.assertEqual(cfg.quantize_colors, 0)

    def test_from_dict_empty_returns_defaults(self) -> None:
        self.assertEqual(ImageTransformConfig.from_dict({}), ImageTransformConfig())


if __name__ == "__main__":
    unittest.main()
