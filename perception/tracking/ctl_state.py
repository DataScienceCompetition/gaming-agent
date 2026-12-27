"""Per-step query snapshot over controller view and tracker (ported from v40 Cell 10)."""
from __future__ import annotations

import collections
import math
from typing import Any

import numpy as np

from ..frame.extractors.blobs import ctl_blobs
from ..frame.extractors.colours import ctl_color_mask
from ..frame.extractors.motion import ctl_motion_mask
from ..frame.extractors.shift import CTL_SHIFT_MIN
from ..frame.extractors.view import CTL_TOL
from ..frame.schemas import Blob

from .tracker import CtlTracker


class CtlState:
    """Pure query snapshot over `ctl_vnow` and `CtlTracker` (0-999 grid)."""

    def __init__(
        self,
        cur: np.ndarray,
        prev: np.ndarray | None,
        mem: dict[str, Any] | None = None,
        t: float = 0.0,
        n: int = 0,
        last: Any = None,
        tracker: CtlTracker | None = None,
    ) -> None:
        self._cur = cur
        self._prev = prev
        self._cache: dict[tuple, Any] = {}
        self.mem = mem if mem is not None else {}
        self.t = t
        self.n = n
        self.last = last
        self.W = self.H = 1000
        self.seen: dict[tuple, list[Blob]] = {}
        self._tracker = tracker if tracker is not None and tracker.view is cur else None
        self._static = self._tracker.static_mask() if self._tracker is not None else None
        sh = self._tracker.shift if self._tracker is not None else (0.0, 0.0, 0.0)
        self.shift = (int(round(sh[0])), int(round(sh[1]))) if sh[2] >= CTL_SHIFT_MIN else (0, 0)

    def find(self, rgb, tol: int = CTL_TOL, min_n: int = 1) -> list[Blob]:
        key = ("f", tuple(int(v) for v in list(rgb)[:3]), int(tol), int(min_n))
        if key not in self._cache:
            d = np.abs(self._cur - np.array(key[1], dtype=np.int16)).max(-1)
            self._cache[key] = ctl_blobs(d <= tol, min_n=min_n, img=self._cur, static=self._static)
        if len(self.seen) < 12:
            self.seen[("find", key[1], key[2])] = self._cache[key]
        return list(self._cache[key])

    def moving(self, tol: int = CTL_TOL, min_n: int = 1) -> list[Blob]:
        key = ("m", int(tol), int(min_n))
        if key not in self._cache:
            if self._prev is None or self._prev.shape != self._cur.shape:
                self._cache[key] = []
            else:
                self._cache[key] = ctl_blobs(
                    ctl_motion_mask(self._cur, self._prev, tol),
                    min_n=min_n,
                    img=self._cur,
                    static=self._static,
                )
        if len(self.seen) < 12:
            self.seen[("moving", key[1])] = self._cache[key]
        return list(self._cache[key])

    def color(self, name: str, min_n: int = 1) -> list[Blob]:
        """Hue/saturation blob finder ('red','orange','yellow','green','cyan','blue','purple','pink','white','black')."""
        nm = str(name).strip().lower()
        key = ("c", nm, int(min_n))
        if key not in self._cache:
            self._cache[key] = ctl_blobs(
                ctl_color_mask(self._cur, nm),
                min_n=min_n,
                img=self._cur,
                static=self._static,
            )
        if len(self.seen) < 12:
            self.seen[("color", nm)] = self._cache[key]
        return list(self._cache[key])

    def me(self) -> Blob | None:
        """The player blob if identified by the tracker, else None."""
        if "me" not in self._cache:
            self._cache["me"] = self._tracker.me() if self._tracker is not None else None
        if len(self.seen) < 12:
            b = self._cache["me"]
            self.seen[("me",)] = [b] if b is not None else []
        return self._cache["me"]

    @staticmethod
    def _xy(a) -> tuple[float, float]:
        return (a.x, a.y) if isinstance(a, Blob) else (float(a[0]), float(a[1]))

    def dist(self, a, b) -> float:
        (ax, ay), (bx, by) = self._xy(a), self._xy(b)
        return math.hypot(ax - bx, ay - by)

    def nearest(self, blobs, x, y=None) -> Blob | None:
        p = self._xy(x) if y is None else (float(x), float(y))
        valid = [b for b in (blobs or []) if isinstance(b, Blob)]
        return min(valid, key=lambda b: (b.x - p[0]) ** 2 + (b.y - p[1]) ** 2) if valid else None

    def pixel(self, x: float, y: float) -> tuple[int, int, int]:
        h, w, _ = self._cur.shape
        px = int(min(w - 1, max(0, x * w / 1000.0)))
        py = int(min(h - 1, max(0, y * h / 1000.0)))
        return tuple(int(v) for v in self._cur[py, px])

    def vel(self, b) -> tuple[float, float]:
        """Estimated (vx, vy) in 0-999 grid units/s for blob or (x, y) point."""
        if b is None or self._tracker is None:
            return (0.0, 0.0)
        x, y = self._xy(b)
        rgb = b.rgb if isinstance(b, Blob) else None
        return self._tracker.vel_of(x, y, rgb)

    def box(self, x0: float, y0: float, x1: float, y1: float) -> tuple[int, int, int, float]:
        """(r, g, b, moved_frac) in 0-999 rectangle."""
        h, w, _ = self._cur.shape
        ix0 = max(0, min(w - 1, int(min(x0, x1) * w / 1000.0)))
        ix1 = max(ix0 + 1, min(w, int(max(x0, x1) * w / 1000.0) + 1))
        iy0 = max(0, min(h - 1, int(min(y0, y1) * h / 1000.0)))
        iy1 = max(iy0 + 1, min(h, int(max(y0, y1) * h / 1000.0) + 1))
        patch = self._cur[iy0:iy1, ix0:ix1]
        m = patch.mean(axis=(0, 1))
        mv = 0.0
        if self._prev is not None and self._prev.shape == self._cur.shape:
            mv = float(ctl_motion_mask(patch, self._prev[iy0:iy1, ix0:ix1], CTL_TOL).mean())
        return (int(m[0]), int(m[1]), int(m[2]), round(mv, 3))

    def row_x(self, y: float, target, tol: int = 40, band: float = 20) -> int | None:
        """Mean x (0-999) of pixels matching RGB tuple or colour name in y +- band."""
        h, w, _ = self._cur.shape
        iy0 = max(0, min(h - 1, int((y - band) * h / 1000.0)))
        iy1 = max(iy0 + 1, min(h, int((y + band) * h / 1000.0) + 1))
        strip = self._cur[iy0:iy1]
        if isinstance(target, str):
            mask = ctl_color_mask(strip, target)
        else:
            rgb = np.array([int(v) for v in list(target)[:3]], dtype=np.int16)
            mask = np.abs(strip - rgb).max(-1) <= int(tol)
        xs = np.nonzero(mask)[1]
        if xs.size < 2:
            return None
        return int(round((float(xs.mean()) + 0.5) * 1000.0 / w))

    def grid(self, x0: float, y0: float, x1: float, y1: float, rows: int, cols: int) -> list[list[tuple[int, int, int]]]:
        """Sample (rows x cols) cell centre mean RGBs inside 0-999 box (max 24x24)."""
        R, C = max(1, min(24, int(rows))), max(1, min(24, int(cols)))
        h, w, _ = self._cur.shape
        out: list[list[tuple[int, int, int]]] = []
        dx, dy = (x1 - x0) / float(C), (y1 - y0) / float(R)
        for r in range(R):
            row: list[tuple[int, int, int]] = []
            cy = int(max(0, min(h - 1, (y0 + (r + 0.5) * dy) * h / 1000.0)))
            for c in range(C):
                cx = int(max(0, min(w - 1, (x0 + (c + 0.5) * dx) * w / 1000.0)))
                p = self._cur[max(0, cy - 1) : min(h, cy + 2), max(0, cx - 1) : min(w, cx + 2)].mean(axis=(0, 1))
                row.append((int(p[0]), int(p[1]), int(p[2])))
            out.append(row)
        return out

    def bfs(self, walkable, start, goal) -> list[tuple[int, int]]:
        """4-neighbour shortest path [(r, c), ...] from start to goal on 2D bool grid (<=64x64)."""
        if not walkable or not walkable[0]:
            return []
        R, C = min(64, len(walkable)), min(64, len(walkable[0]))
        sr, sc = int(start[0]), int(start[1])
        gr, gc = int(goal[0]), int(goal[1])
        if not (0 <= sr < R and 0 <= sc < C and 0 <= gr < R and 0 <= gc < C):
            return []
        if (sr, sc) == (gr, gc):
            return [(sr, sc)]
        q = collections.deque([(sr, sc)])
        par: dict[tuple[int, int], tuple[int, int] | None] = {(sr, sc): None}
        while q:
            r, c = q.popleft()
            for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                if (
                    0 <= nr < R
                    and 0 <= nc < C
                    and (nr, nc) not in par
                    and (walkable[nr][nc] or (nr, nc) == (gr, gc))
                ):
                    par[(nr, nc)] = (r, c)
                    if (nr, nc) == (gr, gc):
                        path: list[tuple[int, int]] = []
                        cur: tuple[int, int] | None = (gr, gc)
                        while cur is not None:
                            path.append(cur)
                            cur = par[cur]
                        path.reverse()
                        return path
                    q.append((nr, nc))
        return []
