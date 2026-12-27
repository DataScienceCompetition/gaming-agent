"""VLM coach prompt formatting & visual diff presentation (ported from v40 Cell 10)."""
from __future__ import annotations

import numpy as np
from PIL import Image

from perception.frame.extractors.blobs import ctl_blobs
from perception.frame.extractors.motion import ctl_motion_mask
from perception.frame.extractors.view import CTL_TOL
from perception.tracking import CtlTracker

DIFF_EPS = 24
DIFF_MIN_SHARE = 0.0005
V34_CTL_V2 = True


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


def describe_player(tracker: CtlTracker) -> str:
    """One-line coach summary about the identified player track."""
    tr = tracker.me_track()
    if tr is not None:
        b = tr["blob"]
        return (
            f'  player (its motion followed your movement keys over {len(tr["hist"])} observations): {b!r} '
            f"rgb({b.r},{b.g},{b.b}) = s.me()"
        )
    if tracker.moves < 8:
        return "  player: not identified yet (s.me() is None until movement keys have moved it)"
    if tracker.follow:
        return (
            "  player: the scene scrolls against your movement keys, so the camera follows the player, who "
            "keeps its place on screen (usually near the middle; s.me() is None: steer by the scene)"
        )
    return "  player: no object followed the movement keys (s.me() is None; find it by colour)"


def ctl_palette(
    cur: np.ndarray,
    prev: np.ndarray | None = None,
    k: int = 9,
    tracker: CtlTracker | None = None,
) -> str:
    """Summarize main colours, largest blobs, moving regions, and player track for the coach."""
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
        lines.append(describe_player(tracker))
    return "\n".join(lines)
