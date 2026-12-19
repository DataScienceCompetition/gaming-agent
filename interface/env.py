"""Pure game environment boundary wrapping a FrameSource.

Zero dependencies on perception, model, or actions:
  reset() -> Observation
  observe() -> Observation
  step(Action | None) -> Observation
"""
from __future__ import annotations

import threading
from typing import Any

from gga.protocol import Action, Observation

from .frame_source import FrameSource


class GameInterface:
    """Thread-safe pure I/O boundary around a FrameSource."""

    def __init__(self, source: FrameSource) -> None:
        self._lock = threading.Lock()
        self.source = source
        self.obs: Observation = self.source.reset()
        self.last_action: Action | None = None

    def reset(self) -> Observation:
        with self._lock:
            self.last_action = None
            self.obs = self.source.reset()
            return self.obs

    def observe(self) -> Observation:
        with self._lock:
            return self.obs

    def step(self, action: Action | None = None) -> Observation:
        with self._lock:
            self.last_action = action
            self.obs = self.source.step(action)
            return self.obs

    def state_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "game_id": self.obs.game_id,
                "step_index": self.obs.step_index,
                "width": self.obs.width,
                "height": self.obs.height,
                "score": self.obs.score,
                "done": self.obs.done,
                "elapsed_s": self.obs.elapsed_s,
                "controls": self.obs.controls,
                "description": self.obs.description,
                "last_action": self.last_action.to_dict() if self.last_action else None,
            }
