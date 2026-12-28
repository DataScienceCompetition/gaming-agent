"""Auto game-area detection and cropping (ported from v40 Cell 10)."""
from __future__ import annotations

import numpy as np
from PIL import Image

CROP = True
CROP_TOL = 20
CROP_MIN_CUT = 0.15
CROP_MIN_SIDE = 0.2
CROP_MARGIN = 0.03
UPSCALE_TO = 448
IMG_SIDE = 1024


def content_box(frame: Image.Image) -> tuple[float, float, float, float] | None:
    """Bounding box (frame px) of everything differing from a flat border colour, or None."""
    fw, fh = frame.size
    k = 4 if min(fw, fh) >= 400 else 1
    a = np.asarray(frame.reduce(k) if k > 1 else frame, dtype=np.int16)
    h, w, _ = a.shape
    ring = np.concatenate(
        [
            a[:2].reshape(-1, 3),
            a[-2:].reshape(-1, 3),
            a[:, :2].reshape(-1, 3),
            a[:, -2:].reshape(-1, 3),
        ]
    )
    bg = np.median(ring, axis=0)
    if (np.abs(ring - bg).max(1) > CROP_TOL).mean() > 0.03:
        return None
    mask = np.abs(a - bg).max(2) > CROP_TOL
    rows = np.flatnonzero(mask.sum(1) >= 2)
    cols = np.flatnonzero(mask.sum(0) >= 2)
    if rows.size == 0 or cols.size == 0:
        return (fw * 0.5, fh * 0.5, fw * 0.5, fh * 0.5)
    sx, sy = fw / w, fh / h
    return (cols[0] * sx, rows[0] * sy, (cols[-1] + 1) * sx, (rows[-1] + 1) * sy)


def crop_scale_img(
    frame: Image.Image,
    fbox: tuple[int, int, int, int] | None,
    max_side: int = IMG_SIDE,
) -> Image.Image:
    """Crop frame to `fbox` (if given), upscale tiny games, and cap at `max_side`."""
    im = frame.crop(fbox) if fbox else frame.copy()
    side = max(im.size)
    if side < UPSCALE_TO:
        k = min(3, -(-UPSCALE_TO // max(1, side)))
        im = im.resize((im.size[0] * k, im.size[1] * k), Image.NEAREST)
    im.thumbnail((max_side, max_side))
    return im
