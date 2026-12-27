"""Output refinement stage (ActionWrapper): raw model output -> gga.protocol.Action."""
from __future__ import annotations

from typing import Any

from gga.protocol import Action
from perception.frame.schemas import ProcessedFrame

from .heuristics import movement_keys
from .input_state import InputState
from .parser import parse_option
from .types import Option


class ActionRefiner:
    """Validates/translates raw model outputs into low-level GGA Actions."""

    def __init__(self) -> None:
        self.inputs = InputState()

    def reset(self) -> None:
        self.inputs = InputState()

    def refine(self, raw_output: Any, frame: ProcessedFrame) -> Action:
        if isinstance(raw_output, Action):
            return raw_output

        option: Option | None
        if isinstance(raw_output, Option):
            option = raw_output
        elif isinstance(raw_output, str):
            option = parse_option(raw_output)
        else:
            option = None

        if option is None:
            return Action("wait", {"duration_ms": 1, "release_inputs": True})

        world = {
            "keys4": movement_keys(frame.raw.controls),
            "player": frame.player_colour,
            "player_at": frame.player_at,
        }
        return self.inputs.play(
            option,
            frame.raw.width,
            frame.raw.height,
            frame.scene,
            world,
        )
