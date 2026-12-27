"""Compact screen fingerprinting (ported from v40 Cell 10)."""
from __future__ import annotations

import hashlib

from PIL import Image


def small_frame(img: Image.Image) -> Image.Image:
    """Downsample frame to 96x54 RGB for fast screen fingerprinting."""
    return img.convert("RGB").resize((96, 54), Image.BILINEAR)


def screen_key(small: Image.Image) -> str:
    """12-hex MD5 fingerprint of a 96x54 RGB frame."""
    return hashlib.md5(small.tobytes()).hexdigest()[:12]
