"""Connected-component blobs of rare cells, as salient frame positions."""
from __future__ import annotations

import numpy as np

from ..schemas import Blob
from .view import CTL_CELL


def _blobs(wanted: list[bool], cols: int, rows: int) -> list[tuple[int, float, float]]:
    blobs, seen = [], set()
    for start in range(len(wanted)):
        if not wanted[start] or start in seen:
            continue
        stack, cells = [start], []
        seen.add(start)
        while stack:
            cell = stack.pop()
            cells.append(cell)
            x, y = cell % cols, cell // cols
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                neighbour = ny * cols + nx
                if 0 <= nx < cols and 0 <= ny < rows and wanted[neighbour] and neighbour not in seen:
                    seen.add(neighbour)
                    stack.append(neighbour)
        blobs.append((
            len(cells),
            sum(c % cols + 0.5 for c in cells) / len(cells) / cols,
            sum(c // cols + 0.5 for c in cells) / len(cells) / rows,
        ))
    return blobs


def extract_salient(
    buckets: list[tuple[int, int, int]],
    counts: dict[tuple[int, int, int], int],
    cols: int,
    rows: int,
    rare_share: float,
    centre_hole: float,
) -> dict[str, tuple[float, float]]:
    """{'salient-big': (x, y), 'salient-near': (x, y)} as frame fractions."""
    limit = rare_share * len(buckets)
    blobs = _blobs([counts[b] < limit for b in buckets], cols, rows)
    out: dict[str, tuple[float, float]] = {}
    if blobs:
        out["salient-big"] = max(blobs)[1:]
        away = [(((x - 0.5) ** 2 + (y - 0.5) ** 2) ** 0.5, x, y) for _, x, y in blobs]
        away = [blob for blob in away if blob[0] >= centre_hole]
        if away:
            out["salient-near"] = min(away)[1:]
    return out


def ctl_blobs(
    mask: np.ndarray,
    limit: int = 40,
    min_n: int = 1,
    img: np.ndarray | None = None,
    static: np.ndarray | None = None,
) -> list[Blob]:
    """8-connected 4px-cell blobs of a boolean (h, w) mask, largest first (v40 Cell 10)."""
    h, w = mask.shape
    C = CTL_CELL
    H2, W2 = -(-h // C) * C, -(-w // C) * C
    m = np.zeros((H2, W2), bool)
    m[:h, :w] = mask
    cm = m.reshape(H2 // C, C, W2 // C, C).any(axis=(1, 3))
    ys, xs = np.nonzero(cm)
    if len(ys) == 0:
        return []
    on = set(zip(ys.tolist(), xs.tolist()))
    lab = np.zeros(cm.shape, np.int32)
    n = 0
    for cell in list(on):
        if cell not in on:
            continue
        n += 1
        on.discard(cell)
        stack = [cell]
        while stack:
            cy, cx = stack.pop()
            lab[cy, cx] = n
            for nb in (
                (cy - 1, cx - 1),
                (cy - 1, cx),
                (cy - 1, cx + 1),
                (cy, cx - 1),
                (cy, cx + 1),
                (cy + 1, cx - 1),
                (cy + 1, cx),
                (cy + 1, cx + 1),
            ):
                if nb in on:
                    on.discard(nb)
                    stack.append(nb)
    plab = np.repeat(np.repeat(lab, C, 0), C, 1)[:h, :w]
    plab = np.where(mask, plab, 0).ravel()
    cnt = np.bincount(plab, minlength=n + 1)
    order = [int(i) for i in np.argsort(-cnt[1:], kind="stable") + 1 if cnt[i] >= min_n][:limit]
    if not order:
        return []
    X = np.tile(np.arange(w), h)
    Y = np.repeat(np.arange(h), w)
    sx = np.bincount(plab, weights=X, minlength=n + 1)
    sy = np.bincount(plab, weights=Y, minlength=n + 1)
    sel = plab > 0
    lb, xb, yb = plab[sel], X[sel], Y[sel]
    x0 = np.full(n + 1, w)
    y0 = np.full(n + 1, h)
    x1 = np.zeros(n + 1, int)
    y1 = np.zeros(n + 1, int)
    np.minimum.at(x0, lb, xb)
    np.minimum.at(y0, lb, yb)
    np.maximum.at(x1, lb, xb)
    np.maximum.at(y1, lb, yb)
    if img is not None and img.shape[:2] == (h, w):
        px = img.reshape(-1, 3)[sel]
        col = [np.bincount(lb, weights=px[:, j], minlength=n + 1) for j in range(3)]
    else:
        col = None
    stc = (
        np.bincount(lb, weights=static.ravel()[sel].astype(np.float64), minlength=n + 1)
        if static is not None and static.shape == (h, w)
        else None
    )
    gx, gy = 1000.0 / w, 1000.0 / h
    out: list[Blob] = []
    for i in order:
        c = cnt[i]
        rgb = (
            (int(col[0][i] / c), int(col[1][i] / c), int(col[2][i] / c))
            if col is not None
            else (0, 0, 0)
        )
        out.append(
            Blob(
                int((sx[i] / c + 0.5) * gx),
                int((sy[i] / c + 0.5) * gy),
                max(1, int((x1[i] - x0[i] + 1) * gx)),
                max(1, int((y1[i] - y0[i] + 1) * gy)),
                int(c),
                int(x0[i] * gx),
                int(y0[i] * gy),
                int((x1[i] + 1) * gx) - 1,
                int((y1[i] + 1) * gy) - 1,
                *rgb,
                static=bool(stc is not None and stc[i] >= 0.9 * c),
            )
        )
    return out
