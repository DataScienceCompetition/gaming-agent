"""Unit tests for perception.frame.extractors.fingerprint."""
from __future__ import annotations

import hashlib
import unittest

from PIL import Image, ImageDraw

from perception.frame.extractors.fingerprint import screen_key, small_frame


class TestFingerprint(unittest.TestCase):
    def test_small_frame_resizes_to_96x54_rgb(self) -> None:
        for size, mode in [((320, 240), "RGB"), ((640, 360), "RGBA"), ((50, 50), "L")]:
            with self.subTest(size=size, mode=mode):
                img = Image.new(mode, size)
                out = small_frame(img)
                self.assertEqual(out.mode, "RGB")
                self.assertEqual(out.size, (96, 54))

    def test_screen_key_matches_md5_prefix_and_is_sensitive(self) -> None:
        a = Image.new("RGB", (300, 200), (15, 25, 35))
        b = a.copy()
        ImageDraw.Draw(b).rectangle([50, 50, 120, 120], fill=(240, 200, 20))

        sa, sb = small_frame(a), small_frame(b)
        ka, kb = screen_key(sa), screen_key(sb)
        self.assertEqual(len(ka), 12)
        self.assertEqual(ka, hashlib.md5(sa.tobytes()).hexdigest()[:12])
        self.assertEqual(ka, screen_key(small_frame(a.copy())))
        self.assertNotEqual(ka, kb)


if __name__ == "__main__":
    unittest.main()
