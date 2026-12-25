"""Visual frame diff and compact screen fingerprinting (ported from v40 Cell 10)."""
from __future__ import annotations

import hashlib

import numpy as np
from PIL import Image

DIFF_EPS = 24
DIFF_MIN_SHARE = 0.0005


def small_frame(img: Image.Image) -> Image.Image:
    """Downsample frame to 96x54 RGB for fast screen fingerprinting."""
    return img.convert("RGB").resize((96, 54), Image.BILINEAR)


def screen_key(small: Image.Image) -> str:
    """12-hex MD5 fingerprint of a 96x54 RGB frame."""
    return hashlib.md5(small.tobytes()).hexdigest()[:12]


def diff_images(prev: Image.Image | None, cur: Image.Image | None) -> Image.Image | None:
    """Changed pixels in colour on dark grey; None when (almost) nothing changed or sizes differ."""
    if prev is None or cur is None:
        return None
    try:
        a = np.asarray(prev.convert("RGB"), dtype=np.int16)
        b = np.asarray(cur.convert("RGB"), dtype=np.int16)
        if a.shape != b.shape:
            return None
        mask = np.abs(a - b).max(axis=2) > DIFF_EPS
        if mask.mean() < DIFF_MIN_SHARE:
            return None
        out = (b.mean(axis=2, keepdims=True).repeat(3, axis=2) * 0.18 + 12).astype(np.uint8)
        out[mask] = b[mask].astype(np.uint8)
        return Image.fromarray(out)
    except Exception:
        return None
