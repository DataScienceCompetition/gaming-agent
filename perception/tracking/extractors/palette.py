"""Structured colour & motion palette extractor (ported from v40 Cell 10 ctl_palette)."""
from __future__ import annotations

import numpy as np

from gga.schemas import Blob, PaletteSummary

from .blobs import CTL_TOL, ctl_blobs
from .motion import ctl_motion_mask

V34_CTL_V2 = True


def extract_palette(
    cur: np.ndarray,
    prev: np.ndarray | None = None,
    k: int = 9,
    static: np.ndarray | None = None,
) -> PaletteSummary:
    """Extract dominant background, colour blobs, and moving blobs into a PaletteSummary."""
    h, w, _ = cur.shape
    q = (cur >> 5).astype(np.int32)
    code = (q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]
    counts = np.bincount(code.ravel(), minlength=512)
    total = float(h * w)

    summary = PaletteSummary()
    shown = 0
    bg: tuple[int, int, int] | None = None
    for c in np.argsort(-counts, kind="stable"):
        nc = counts[c]
        if nc < max(4, total * 0.0002) or shown >= k:
            break
        mask = code == c
        r, g, b = (int(v) for v in cur[mask].mean(0))
        share = nc / total
        if summary.background is None and not summary.colours and share >= 0.25:
            bg = (r, g, b)
            summary.background = (bg, share)
            continue
        if bg is not None and max(abs(r - bg[0]), abs(g - bg[1]), abs(b - bg[2])) < CTL_TOL:
            continue
        bl = ctl_blobs(mask, limit=999, min_n=2, static=static)
        if not bl:
            continue
        shown += 1
        summary.colours.append(((r, g, b), share, bl))

    if prev is not None and prev.shape == cur.shape:
        summary.has_motion = True
        mm = ctl_motion_mask(cur, prev, CTL_TOL)
        summary.moving = ctl_blobs(mm, limit=6, min_n=2, img=cur)
        if V34_CTL_V2 and int(mm.sum()) >= 4:
            mc = np.bincount(code[mm].ravel(), minlength=512)
            for c in np.argsort(-mc, kind="stable")[:10]:
                if mc[c] < 3 or len(summary.moving_colours) >= 5:
                    break
                mmask = mm & (code == c)
                mr, mg, mb = (int(v) for v in cur[mmask].mean(0))
                if bg is not None and max(abs(mr - bg[0]), abs(mg - bg[1]), abs(mb - bg[2])) < CTL_TOL:
                    continue
                mbl: list[Blob] = ctl_blobs(mmask, limit=3, min_n=2, static=static)
                if mbl:
                    summary.moving_colours.append(((mr, mg, mb), mbl))
    return summary
