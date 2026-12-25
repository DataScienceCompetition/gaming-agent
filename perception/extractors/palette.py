"""Coach-facing colour palette & motion summary (ported from v40 Cell 10)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .blobs import ctl_blobs
from .motion import ctl_motion_mask
from .view import CTL_TOL

if TYPE_CHECKING:
    from ..tracker import CtlTracker

V34_CTL_V2 = True


def ctl_palette(
    cur: np.ndarray,
    prev: np.ndarray | None = None,
    k: int = 9,
    tracker: CtlTracker | None = None,
) -> str:
    """Summarize main colours, largest blobs, moving regions, and player track."""
    h, w, _ = cur.shape
    static = tracker.static_mask() if tracker is not None else None
    q = (cur >> 5).astype(np.int32)
    code = (q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]
    counts = np.bincount(code.ravel(), minlength=512)
    total = float(h * w)
    lines: list[str] = []
    shown = 0
    bg: tuple[int, int, int] | None = None
    for c in np.argsort(-counts, kind="stable"):
        nc = counts[c]
        if nc < max(4, total * 0.0002) or shown >= k:
            break
        mask = code == c
        r, g, b = (int(v) for v in cur[mask].mean(0))
        share = nc / total
        if not lines and share >= 0.25:
            lines.append(f"  background ({r},{g},{b}) {share:.0%}")
            bg = (r, g, b)
            continue
        if bg is not None and max(abs(r - bg[0]), abs(g - bg[1]), abs(b - bg[2])) < CTL_TOL:
            continue
        bl = ctl_blobs(mask, limit=999, min_n=2, static=static)
        if not bl:
            continue
        shown += 1
        more = f" (+{len(bl) - 6} more)" if len(bl) > 6 else ""
        lines.append(f"  ({r},{g},{b}) {100 * share:.1f}%: " + " ".join(map(repr, bl[:6])) + more)
    if prev is not None and prev.shape == cur.shape:
        mm = ctl_motion_mask(cur, prev, CTL_TOL)
        mv = ctl_blobs(mm, limit=6, min_n=2, img=cur)
        lines.append("  moving now: " + (" ".join(map(repr, mv)) if mv else "nothing"))
        if V34_CTL_V2 and int(mm.sum()) >= 4:
            mc = np.bincount(code[mm].ravel(), minlength=512)
            m_parts: list[str] = []
            for c in np.argsort(-mc, kind="stable")[:10]:
                if mc[c] < 3 or len(m_parts) >= 5:
                    break
                mmask = mm & (code == c)
                mr, mg, mb = (int(v) for v in cur[mmask].mean(0))
                if bg is not None and max(abs(mr - bg[0]), abs(mg - bg[1]), abs(mb - bg[2])) < CTL_TOL:
                    continue
                mbl = ctl_blobs(mmask, limit=3, min_n=2, static=static)
                if mbl:
                    m_parts.append(f"({mr},{mg},{mb}): " + " ".join(map(repr, mbl[:2])))
            if m_parts:
                lines.append("  moving colours: " + " | ".join(m_parts))
    if tracker is not None:
        lines.append(tracker.describe())
    return "\n".join(lines)
