"""Stateful object & player tracker over controller views (ported from v40 Cell 10)."""
from __future__ import annotations

import collections
import math
import re

import numpy as np

from .extractors.blobs import ctl_blobs
from .extractors.shift import CTL_SHIFT_MIN, ctl_scene_shift
from .extractors.view import CTL_TOL
from .schemas import Blob

CTL_STATIC_S = 5.0
CTL_TRACK_R = 120
CTL_ME_N = 10
CTL_ME_EV = 3
CTL_ME_R = 0.75

_DIRS = {
    "a": (-1, 0),
    "arrowleft": (-1, 0),
    "left": (-1, 0),
    "d": (1, 0),
    "arrowright": (1, 0),
    "right": (1, 0),
    "w": (0, -1),
    "arrowup": (0, -1),
    "up": (0, -1),
    "s": (0, 1),
    "arrowdown": (0, 1),
    "down": (0, 1),
}


def ctl_keys_dir(cmd: str | None) -> tuple[float, float] | None:
    """Unit direction (x, y on 0-999 grid, y down) of movement keys in a command line."""
    if not cmd:
        return None
    dirs = {_DIRS[t] for t in re.split(r"[\s;+,]+", str(cmd).lower()) if t in _DIRS}
    ux, uy = sum(d[0] for d in dirs), sum(d[1] for d in dirs)
    if ux == 0 and uy == 0:
        return None
    m = math.hypot(ux, uy)
    return (ux / m, uy / m)


def _near_rgb(a: tuple[int, int, int], b: tuple[int, int, int], tol: int = 48) -> bool:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[2] - b[2])) <= tol


def _key_events(h) -> int:
    """How many times the held keys changed over a track's history."""
    return sum(1 for p, q in zip(h, list(h)[1:]) if (p[0], p[1]) != (q[0], q[1]))


def _responses(h) -> int:
    """How many key changes the track answered by moving along the new keys."""
    h = list(h)
    n = 0
    for i in range(1, len(h)):
        ux, uy = h[i][0], h[i][1]
        if (ux, uy) == (h[i - 1][0], h[i - 1][1]) or (ux, uy) == (0.0, 0.0):
            continue
        if any(
            h[j][2] * ux + h[j][3] * uy >= max(3.0, abs(h[j][2] * uy - h[j][3] * ux))
            for j in (i, i + 1)
            if j < len(h) and (h[j][0], h[j][1]) == (ux, uy)
        ):
            n += 1
    return n


def _sprite(b: Blob) -> bool:
    """Shaped like a sprite: bars/lines/sky chunks are excluded."""
    return max(b.w, b.h) <= 3.5 * min(b.w, b.h) and max(b.w, b.h) <= 180


def _worldly(h) -> bool:
    """True when most of a track's moves were made by distant objects too."""
    mov = [s for s in h if abs(s[2]) + abs(s[3]) >= 3]
    shr = sum(1 for s in mov if len(s) > 6 and s[6])
    return shr >= 3 and shr >= 0.4 * len(mov)


class CtlTracker:
    """Tracks objects across observations, estimates camera scroll, and identifies the player."""

    def __init__(self) -> None:
        self.prior: tuple[tuple[int, int, int], int] | None = None
        self.reset()

    def reset(self) -> None:
        self.view: np.ndarray | None = None
        self.prev: np.ndarray | None = None
        self.changed_t: np.ndarray | None = None
        self.tracks: list[dict] = []
        self.t: float = 0.0
        self.moves: int = 0
        self.u_prev: tuple[float, float] = (0.0, 0.0)
        self.shift: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.ghist: collections.deque = collections.deque(maxlen=40)
        self.follow: bool = False
        self.follow_known: bool = False
        self.me_ref: dict | None = None
        self._me: tuple[float | None, dict | None] = (None, None)
        self.last_cmd: str | None = None
        self.last_scene: bool = False

    def static_mask(self) -> np.ndarray | None:
        if self.changed_t is None:
            return None
        return (self.t - self.changed_t) >= CTL_STATIC_S

    def update(
        self,
        view: np.ndarray | None,
        t: float,
        cmd: str | None = None,
        scene_change: bool = False,
    ) -> None:
        """Update tracks from a `ctl_view` array at timestamp `t`."""
        if view is None:
            return
        if self.view is not None and view.shape != self.view.shape:
            self.reset()
        static = self.static_mask()
        self.prev, self.view, self.t = self.view, view, float(t)
        if self.changed_t is None:
            self.changed_t = np.full(view.shape[:2], self.t, np.float32)
        elif self.prev is not None:
            self.changed_t[np.abs(view - self.prev).max(-1) > CTL_TOL] = self.t
        if scene_change:
            self.tracks = []
            self.ghist.clear()
            self.follow = self.follow_known = False
        self.last_cmd, self.last_scene = cmd, bool(scene_change)
        u = ctl_keys_dir(cmd) or (0.0, 0.0)
        self.moves += int(u != (0.0, 0.0))
        h, w = view.shape[:2]
        if self.prev is not None and not scene_change:
            dx, dy, pk = ctl_scene_shift(self.prev, view, static)
            self.shift = (dx * 1000.0 / w, dy * 1000.0 / h, pk)
        else:
            self.shift = (0.0, 0.0, 0.0)
        gx, gy, pk = self.shift
        if pk >= CTL_SHIFT_MIN:
            self.ghist.append((u[0], u[1], -gx, -gy, self.u_prev[0], self.u_prev[1]))
            if len(self.ghist) >= 10 and _key_events(self.ghist) >= CTL_ME_EV:
                r, gain = self._fit(self.ghist)
                self.follow = (r >= 0.6 and gain >= 2.0) or (self.follow and r >= 0.35)
                self.follow_known = True
        self._match(self._objects(view), u)
        self.u_prev = u

    def _objects(self, view: np.ndarray) -> list[Blob]:
        h, w, _ = view.shape
        q = (view >> 5).astype(np.int32)
        code = (q[..., 0] << 6) | (q[..., 1] << 3) | q[..., 2]
        counts = np.bincount(code.ravel(), minlength=512)
        total = float(h * w)
        order = np.argsort(-counts, kind="stable")
        out: list[Blob] = []
        static = self.static_mask()
        for c in order[:24]:
            nc = counts[c]
            if nc < 3:
                break
            if nc > 0.2 * total:
                continue
            out.extend(
                b
                for b in ctl_blobs(code == c, limit=12, min_n=2, img=view, static=static)
                if b.n <= 0.04 * total and b.w <= 300 and b.h <= 300
            )
            if len(out) >= 80:
                break
        return out

    def _match(self, objs: list[Blob], u: tuple[float, float]) -> None:
        t, cand = self.t, {}
        gx, gy, pk = self.shift
        known_shift = pk >= CTL_SHIFT_MIN
        for i, tr in enumerate(self.tracks):
            for j, b in enumerate(objs):
                r = b.n / max(1, tr["n"])
                if 0.5 <= r <= 2.0 and _near_rgb(b.rgb, tr["rgb"]):
                    d = math.hypot(b.x - tr["x"], b.y - tr["y"])
                    if known_shift:
                        d = min(d, math.hypot(b.x - tr["x"] - gx, b.y - tr["y"] - gy))
                    if d <= CTL_TRACK_R:
                        cand.setdefault(i, []).append((d, j))
        pairs = []
        for i, lst in cand.items():
            lst.sort()
            pairs.extend((d, i, j) for d, j in lst)
        pairs.sort()
        ti, oj = set(), set()
        matched = []
        for _, i, j in pairs:
            if i in ti or j in oj:
                continue
            ti.add(i)
            oj.add(j)
            lst = cand[i]
            amb = len(lst) > 1 and lst[1][0] < max(1.5 * lst[0][0], lst[0][0] + 15)
            matched.append((self.tracks[i], objs[j], amb))

        mv_list = [
            (b.x, b.y, b.x - tr["x"], b.y - tr["y"], max(b.w, b.h))
            for tr, b, _ in matched
            if not b.static
        ]
        mv = np.array(mv_list, np.float32).reshape(-1, 5)
        for tr, b, amb in matched:
            if not amb and known_shift:
                dx, dy = b.x - tr["x"], b.y - tr["y"]
                rx, ry = dx - gx, dy - gy
                shared = False
                m = math.hypot(dx, dy)
                if m >= 4 and len(mv) > 2:
                    far = np.hypot(mv[:, 0] - b.x, mv[:, 1] - b.y) > np.maximum(
                        120.0, 0.75 * (mv[:, 4] + max(b.w, b.h))
                    )
                    same = np.hypot(mv[:, 2] - dx, mv[:, 3] - dy) <= max(5.0, 0.25 * m)
                    shared = int((far & same).sum()) >= 2
                tr["hist"].append((u[0], u[1], rx, ry, self.u_prev[0], self.u_prev[1], shared))
                if u != (0.0, 0.0) and rx * u[0] + ry * u[1] >= 3:
                    tr["mt"] = t
            dt_tr = max(0.05, t - tr["seen"]) if tr.get("seen") is not None else 0.2
            if dt_tr <= 0.8:
                ivx, ivy = (b.x - tr["x"]) / dt_tr, (b.y - tr["y"]) / dt_tr
                pvx, pvy = tr.get("vx", ivx), tr.get("vy", ivy)
                vx, vy = 0.55 * ivx + 0.45 * pvx, 0.55 * ivy + 0.45 * pvy
            else:
                vx, vy = 0.0, 0.0
            tr.update(x=b.x, y=b.y, n=b.n, rgb=b.rgb, blob=b, seen=t, vx=vx, vy=vy)

        pr = self.prior
        for j, b in enumerate(objs):
            if j in oj:
                continue
            known = pr is not None and _near_rgb(b.rgb, pr[0]) and 0.5 <= b.n / max(1, pr[1]) <= 2.0
            self.tracks.append(
                {
                    "x": b.x,
                    "y": b.y,
                    "n": b.n,
                    "rgb": b.rgb,
                    "blob": b,
                    "seen": t,
                    "known": known,
                    "hist": collections.deque(maxlen=24),
                    "mt": -1e9,
                    "vx": 0.0,
                    "vy": 0.0,
                }
            )
        self.tracks = [tr for tr in self.tracks if t - tr["seen"] <= 1.0][-150:]

    @staticmethod
    def _fit(h) -> tuple[float, float]:
        """(correlation, gain) of a track's moves with the held keys, best of lag 0 and lag 1."""
        n = len(h)
        best = (0.0, 0.0)
        for k in (0, 4):
            mux = sum(s[k] for s in h) / n
            muy = sum(s[k + 1] for s in h) / n
            mdx = sum(s[2] for s in h) / n
            mdy = sum(s[3] for s in h) / n
            cov = vu = vd = 0.0
            for s in h:
                ax, ay, bx, by = s[k] - mux, s[k + 1] - muy, s[2] - mdx, s[3] - mdy
                cov += ax * bx + ay * by
                vu += ax * ax + ay * ay
                vd += bx * bx + by * by
            if vu < 0.5 or vd < 1e-6:
                continue
            r = cov / math.sqrt(vu * vd)
            if r > best[0]:
                best = (r, cov / vu)
        return best

    def me_track(self) -> dict | None:
        """The player's track (its 'blob' is in this observation), or None."""
        if self._me[0] == self.t:
            return self._me[1]
        best = None
        scrolls = sum(1 for g in self.ghist if g[2] or g[3])
        if not self.follow and (self.follow_known or scrolls < 2):
            cands = []
            for tr in self.tracks:
                h, kn, b = tr["hist"], tr["known"], tr["blob"]
                tr["r"] = 0.0
                if (
                    tr["seen"] != self.t
                    or b.static
                    or len(h) < (4 if kn else CTL_ME_N)
                    or _key_events(h) < (1 if kn else CTL_ME_EV)
                    or _responses(h) < (1 if kn else 2)
                    or not _sprite(b)
                    or _worldly(h)
                ):
                    continue
                r, gain = self._fit(h)
                tr["r"] = r
                if r >= (CTL_ME_R - 0.1 if kn else CTL_ME_R) and gain >= 2.0:
                    cands.append(tr)
            if cands:
                best = max(cands, key=lambda tr: tr["r"])
                near = [tr for tr in cands if math.hypot(tr["x"] - best["x"], tr["y"] - best["y"]) < 60]
                best = max(near, key=lambda tr: tr["n"])
                self.prior = (best["rgb"], best["n"])
            else:
                last = self.me_ref
                if (
                    last is not None
                    and self.t - last["seen"] <= 0.6
                    and not last["blob"].static
                    and _sprite(last["blob"])
                    and not _worldly(last["hist"])
                    and any(tr is last for tr in self.tracks)
                ):
                    h = last["hist"]
                    if _key_events(h) < CTL_ME_EV or self._fit(h)[0] >= 0.3:
                        best = last
        self.me_ref = best
        self._me = (self.t, best)
        return best

    def me(self) -> Blob | None:
        """The player's blob in this observation, or None."""
        tr = self.me_track()
        return tr["blob"] if tr is not None else None

    def vel_of(self, x: float, y: float, rgb: tuple[int, int, int] | None = None) -> tuple[float, float]:
        best, bd = None, 55.0
        for tr in self.tracks:
            if self.t - tr["seen"] > 0.4:
                continue
            if rgb is not None and not _near_rgb(tr["rgb"], rgb, tol=70):
                continue
            d = math.hypot(tr["x"] - x, tr["y"] - y)
            if d < bd:
                bd, best = d, tr
        return (float(best["vx"]), float(best["vy"])) if best is not None else (0.0, 0.0)

    def describe(self) -> str:
        """One-line coach summary about the player track."""
        tr = self.me_track()
        if tr is not None:
            b = tr["blob"]
            return (
                f'  player (its motion followed your movement keys over {len(tr["hist"])} observations): {b!r} '
                f"rgb({b.r},{b.g},{b.b}) = s.me()"
            )
        if self.moves < 8:
            return "  player: not identified yet (s.me() is None until movement keys have moved it)"
        if self.follow:
            return (
                "  player: the scene scrolls against your movement keys, so the camera follows the player, who "
                "keeps its place on screen (usually near the middle; s.me() is None: steer by the scene)"
            )
        return "  player: no object followed the movement keys (s.me() is None; find it by colour)"
