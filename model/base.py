"""Model contract and a simple baseline policy for testing the 5-stage loop."""
from __future__ import annotations

from typing import Any, Protocol

from gga.schemas import TrackedFrame


class AgentModel(Protocol):
    """Contract for any trainable model, LLM, or heuristic agent."""

    def reset(self) -> None: ...

    def predict(self, tracked: TrackedFrame) -> Any: ...


class HeuristicBaselineModel:
    """Minimal baseline for the built-in arcade testbed.

    Returns option-grammar strings; replace this with your trained model or
    VLM without changing interface/, perception/, actions/, or loop.py.
    """

    def __init__(self, target_colour: str = "cyan", hazard_colour: str = "red") -> None:
        self.target_colour = target_colour
        self.hazard_colour = hazard_colour
        self._menu_scene = None

    def reset(self) -> None:
        self._menu_scene = None

    def predict(self, tracked: TrackedFrame) -> str:
        frame = tracked.frame
        if self._menu_scene is None:
            self._menu_scene = frame.scene
            return "tap Space"

        if frame.scene.ink_match(self._menu_scene) > 0.75:
            return "tap Space"

        origin = frame.player_at or (0.5, 0.5)
        hazard = frame.scene.nearest(self.hazard_colour, origin)
        if hazard is not None and hazard[0] < 0.16:
            return f"away {self.hazard_colour}"

        if frame.scene.nearest(self.target_colour, origin) is not None:
            return f"toward {self.target_colour}"

        return "wait"
