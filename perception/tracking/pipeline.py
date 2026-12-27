"""Tracking pipeline: (ProcessedFrame, prev_cmd) -> TrackedFrame."""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from ..frame.schemas import ProcessedFrame

from .config import TrackingConfig
from .ctl_state import CtlState
from .schemas import TrackedFrame
from .tracker import CtlTracker


class TrackingPipeline:
    """Temporal object/player tracker running after stateless perception."""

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
        self._prev_view = frame.ctl_vnow
        self._step_n += 1
        return TrackedFrame(
            frame=frame,
            ctl_state=ctl_state,
            player_blob=self._tracker.me(),
            shift=self._tracker.shift,
        )
