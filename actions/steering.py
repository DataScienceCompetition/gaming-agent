"""Movement and aiming key-string helpers (ported from v40 Cell 10 CtlState)."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING

from perception.frame.schemas import Blob

if TYPE_CHECKING:
    from perception.tracking import CtlState


def _xy(a) -> tuple[float, float]:
    return (a.x, a.y) if isinstance(a, Blob) else (float(a[0]), float(a[1]))


def _kset(keys: str) -> tuple[str, str, str, str]:
    if str(keys).lower().startswith("arrow"):
        return ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown")
    return ("a", "d", "w", "s")


def lead(
    state: CtlState,
    target,
    shooter,
    speed: float = 700.0,
) -> tuple[int, int]:
    """Intercept (ix, iy) on 0-999 grid aiming at moving target from shooter."""
    tx, ty = _xy(target)
    sx, sy = _xy(shooter)
    vx, vy = state.vel(target)
    spd = max(50.0, float(speed))
    dt = min(0.8, math.hypot(tx - sx, ty - sy) / spd)
    return (
        int(max(0, min(999, round(tx + vx * dt)))),
        int(max(0, min(999, round(ty + vy * dt)))),
    )


def steer(src, dst, keys: str = "wasd", dead: float = 25) -> str:
    """Movement keys string ('a+w', 'd', '') to move src toward dst."""
    (sx, sy), (tx, ty) = _xy(src), _xy(dst)
    L, R, U, D = _kset(keys)
    ks: list[str] = []
    if tx - sx < -dead:
        ks.append(L)
    elif tx - sx > dead:
        ks.append(R)
    if ty - sy < -dead:
        ks.append(U)
    elif ty - sy > dead:
        ks.append(D)
    return "+".join(ks)


def dodge(
    state: CtlState,
    hazards,
    p,
    r: float = 160,
    keys: str = "wasd",
    margin: float = 90,
) -> str:
    """Repulsive movement keys string away from nearby/approaching hazards and walls."""
    px, py = _xy(p)
    fx = fy = 0.0
    r2 = float(r) * float(r)
    for h in hazards or ():
        hx, hy = _xy(h)
        dx, dy = px - hx, py - hy
        d2 = dx * dx + dy * dy
        if d2 < 1.0 or d2 > r2:
            continue
        d = math.sqrt(d2)
        vx, vy = state.vel(h)
        approaching = 1.6 if (vx * dx + vy * dy) > 20.0 * d else 1.0
        w = approaching / max(20.0, d2)
        fx += dx * w
        fy += dy * w

    if px < margin:
        fx += (margin - px) / (margin * margin * 1.5)
    elif px > 999 - margin:
        fx -= (px - (999 - margin)) / (margin * margin * 1.5)
    if py < margin:
        fy += (margin - py) / (margin * margin * 1.5)
    elif py > 999 - margin:
        fy -= (py - (999 - margin)) / (margin * margin * 1.5)
    if math.hypot(fx, fy) < 1e-5:
        return ""
    L, R, U, D = _kset(keys)
    mag = math.hypot(fx, fy)
    ks: list[str] = []
    if fx / mag < -0.35:
        ks.append(L)
    elif fx / mag > 0.35:
        ks.append(R)
    if fy / mag < -0.35:
        ks.append(U)
    elif fy / mag > 0.35:
        ks.append(D)
    return "+".join(ks)


def rot_steer(
    pos,
    heading_xy,
    target,
    accel: str = "ArrowUp",
    rev: str = "ArrowDown",
    left: str = "ArrowLeft",
    right: str = "ArrowRight",
) -> str:
    """Top-down car/ship rotational steering keys toward target given heading (hx, hy)."""
    (px, py), (tx, ty) = _xy(pos), _xy(target)
    hx, hy = float(heading_xy[0]), float(heading_xy[1])
    hm = math.hypot(hx, hy)
    dx, dy = tx - px, ty - py
    dm = math.hypot(dx, dy)
    if hm < 1e-3 or dm < 10.0:
        return str(accel)
    hx /= hm
    hy /= hm
    dx /= dm
    dy /= dm
    cross = hx * dy - hy * dx
    dot = hx * dx + hy * dy
    turn = right if cross > 0.14 else (left if cross < -0.14 else "")
    if dot < -0.5:
        return f"{rev}+{turn}" if turn else f"{rev}+{left}"
    return f"{accel}+{turn}" if turn else str(accel)
