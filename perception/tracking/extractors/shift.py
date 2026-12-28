"""Camera / scene scroll estimation via FFT phase correlation (ported from v40 Cell 10)."""
from __future__ import annotations

import numpy as np

from .blobs import CTL_TOL

CTL_SHIFT_MIN = 0.12

_WIN: dict[tuple[int, int], np.ndarray] = {}


def _gray(v: np.ndarray) -> np.ndarray:
    return v[..., 0] * 0.299 + v[..., 1] * 0.587 + v[..., 2] * 0.114


def ctl_scene_shift(
    prev: np.ndarray | None,
    cur: np.ndarray | None,
    static: np.ndarray | None = None,
) -> tuple[int, int, float]:
    """(dx, dy, strength): how far (px) the scene as a whole moved from prev to cur."""
    if prev is None or cur is None or prev.shape != cur.shape:
        return 0, 0, 0.0
    h, w = cur.shape[:2]
    area = h * w
    live = np.ones((h, w), bool) if static is None or static.shape != (h, w) else ~static
    c0 = int(((np.abs(cur - prev).max(-1) > CTL_TOL) & live).sum())
    if c0 < max(20, 0.03 * area):
        return 0, 0, 1.0
    big = 0.0 if c0 >= 0.25 * area else 1.0
    a, b = _gray(prev).astype(np.float32), _gray(cur).astype(np.float32)
    if not live.all():
        a[~live] = a[live].mean()
        b[~live] = b[live].mean()
    win = _WIN.get((h, w))
    if win is None:
        win = _WIN[(h, w)] = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    F = np.fft.rfft2((a - a.mean()) * win)
    G = np.fft.rfft2((b - b.mean()) * win)
    R = G * np.conj(F)
    R /= np.abs(R) + 1e-9
    r = np.fft.irfft2(R, s=(h, w))
    r[0, 0] = -1.0
    best = None
    for i in np.argpartition(r.ravel(), -5)[-5:]:
        dy, dx = divmod(int(i), w)
        dy = dy - h if dy > h // 2 else dy
        dx = dx - w if dx > w // 2 else dx
        if abs(dx) >= w // 3 or abs(dy) >= h // 3:
            continue
        ys, xs = slice(max(0, dy), h + min(0, dy)), slice(max(0, dx), w + min(0, dx))
        ys0, xs0 = slice(max(0, -dy), h + min(0, -dy)), slice(max(0, -dx), w + min(0, -dx))
        c, m = cur[ys, xs], live[ys, xs]
        cg = int(((np.abs(c - prev[ys0, xs0]).max(-1) > CTL_TOL) & m).sum())
        cz = int(((np.abs(c - prev[ys, xs]).max(-1) > CTL_TOL) & m).sum())
        if cg <= 0.5 * cz and cz - cg >= 0.03 * area and (best is None or cz - cg > best[0]):
            best = (cz - cg, dx, dy, 1.0 - cg / max(1, cz))
    if best is None:
        return 0, 0, big
    return best[1], best[2], best[3]
