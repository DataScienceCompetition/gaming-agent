"""Motion masks and stillness detection on controller views (ported from v40 Cell 10)."""
from __future__ import annotations

import numpy as np

from .blobs import CTL_TOL

CTL_STILL = 8
CTL_STILL_PX = 4


def ctl_motion_mask(cur: np.ndarray, prev: np.ndarray, tol: int = CTL_TOL) -> np.ndarray:
    """Fast channel-wise motion mask (avoids 3D abs/max allocation)."""
    m = np.abs(cur[..., 0] - prev[..., 0]) > tol
    m |= np.abs(cur[..., 1] - prev[..., 1]) > tol
    m |= np.abs(cur[..., 2] - prev[..., 2]) > tol
    return m


def ctl_still(cur: np.ndarray | None, prev: np.ndarray | None) -> bool:
    """True when (almost) no pixel of the game area changed between two controller views."""
    if cur is None or prev is None or cur.shape != prev.shape:
        return False
    return int(ctl_motion_mask(cur, prev, CTL_TOL).sum()) < CTL_STILL_PX
