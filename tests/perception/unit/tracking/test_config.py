"""Unit tests for perception.tracking.config.TrackingConfig."""
from __future__ import annotations

import unittest

from perception.tracking.config import TrackingConfig


class TestTrackingConfig(unittest.TestCase):
    def test_defaults(self) -> None:
        cfg = TrackingConfig()
        self.assertTrue(cfg.enabled)

    def test_to_dict_from_dict_roundtrip_and_unknown_ignored(self) -> None:
        cfg = TrackingConfig(enabled=False)
        self.assertEqual(TrackingConfig.from_dict(cfg.to_dict()), cfg)
        self.assertEqual(
            TrackingConfig.from_dict({"enabled": False, "extra_key": 42}),
            cfg,
        )
        self.assertEqual(TrackingConfig.from_dict({}), TrackingConfig())


if __name__ == "__main__":
    unittest.main()
