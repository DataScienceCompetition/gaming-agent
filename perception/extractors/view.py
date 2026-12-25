"""Pixel-exact controller view downsampler (ported from v40 Cell 10)."""
from __future__ import annotations

import numpy as np
from PIL import Image

CTL_SIDE = 256
CTL_CELL = 4
CTL_TOL = 30


def ctl_view(frame: Image.Image, fbox: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Keep the most distinct RGB pixel per k x k block, as an int16 (h, w, 3) array."""
    im = frame.crop(fbox) if fbox else frame
    pixels = np.asarray(im.convert("RGB"))
    h, w, _ = pixels.shape
    k = max(1, min(h, w, -(-max(w, h) // CTL_SIDE)))
    if k == 1:
        return pixels.astype(np.int16)
    H2, W2 = (h // k) * k, (w // k) * k
    pixels = pixels[:H2, :W2]
    sample = pixels[:: 2 * k, :: 2 * k].reshape(-1, 3).astype(np.int16)
    q = sample >> 4
    code = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]
    vals, counts = np.unique(code, return_counts=True)
    bg = sample[code == vals[counts.argmax()]].mean(0).astype(np.int16)
    distance = np.empty((H2, W2), dtype=np.int16)
    scratch = np.empty_like(distance)
    np.subtract(pixels[..., 0], bg[0], dtype=np.int16, out=distance)
    np.abs(distance, out=distance)
    for channel in (1, 2):
        np.subtract(pixels[..., channel], bg[channel], dtype=np.int16, out=scratch)
        np.abs(scratch, out=scratch)
        np.maximum(distance, scratch, out=distance)
    blocks = (
        distance.reshape(H2 // k, k, W2 // k, k)
        .transpose(0, 2, 1, 3)
        .reshape(H2 // k, W2 // k, k * k)
    )
    by, bx = np.divmod(blocks.argmax(-1), k)
    yy = np.arange(H2 // k)[:, None] * k + by
    xx = np.arange(W2 // k)[None, :] * k + bx
    return pixels[yy, xx].astype(np.int16)
