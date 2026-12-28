"""Tracking pipeline: (ProcessedFrame, prev_cmd) -> TrackedFrame."""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from gga.schemas import ProcessedFrame, TrackedFrame

from .config import TrackingConfig
from .ctl_state import CtlState
from .extractors.palette import extract_palette
from .tracker import CtlTracker


class TrackingPipeline:
    """Temporal object/player tracker running after frame perception."""

    def __init__(self, config: TrackingConfig | None = None) -> None:
        self.config = config or TrackingConfig()
        self._tracker = CtlTracker()
        self._prev_view: np.ndarray | None = None
        self._mem: dict[str, Any] = {}
        self._step_n: int = 0

    def reset(self) -> None:
        self._tracker.reset()
        self._prev_view = None
        self._mem.clear()
        self._step_n = 0

    def process(
        self,
        frame: ProcessedFrame,
        cmd: str | None = None,
        scene_change: bool = False,
        t: float | None = None,
    ) -> TrackedFrame:
        if not self.config.enabled or frame.ctl_vnow is None:
            return TrackedFrame(frame=frame)

        ts = float(t) if t is not None else time.monotonic()
        self._tracker.update(frame.ctl_vnow, ts, cmd=cmd, scene_change=scene_change)
        ctl_state = CtlState(
            cur=frame.ctl_vnow,
            prev=self._prev_view,
            mem=self._mem,
            t=ts,
            n=self._step_n,
            last=None,
            tracker=self._tracker,
        )
        palette = extract_palette(
            frame.ctl_vnow,
            prev=self._prev_view,
            static=self._tracker.static_mask(),
        )
        self._prev_view = frame.ctl_vnow
        self._step_n += 1

        me_tr = self._tracker.me_track()
        return TrackedFrame(
            frame=frame,
            ctl_state=ctl_state,
            player_blob=me_tr["blob"] if me_tr is not None else None,
            player_hist_len=len(me_tr["hist"]) if me_tr is not None else 0,
            moves=self._tracker.moves,
            follow=self._tracker.follow,
            shift=self._tracker.shift,
            palette=palette,
        )
