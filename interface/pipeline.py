"""Pipeline connecting FrameSource -> Perception/Transforms -> Actions/InputState."""
from __future__ import annotations

import threading
from typing import Any

from actions import InputState, Option, default_options, movement_keys, parse_option
from gga.protocol import Action, Observation
from perception import ImageTransformConfig, Scene, apply_transforms, render_debug_overlay


class InterfacePipeline:
    """Thread-safe coordinator for frame capture, image transforms, and actions."""

    def __init__(self, source) -> None:
        self._lock = threading.Lock()
        self.source = source
        self.transform_cfg = ImageTransformConfig()
        self.inputs = InputState()
        self.obs: Observation = self.source.reset()
        self.prev_scene: Scene | None = None
        self.scene: Scene | None = None
        self.transformed_jpeg: bytes = self.obs.jpeg
        self.debug_jpeg: bytes = self.obs.jpeg
        self.last_action: Action | None = None
        self.last_option: str = ""
        self.player_colour: str = "green"
        self.player_at: tuple[float, float] | None = None
        self.frame_distance: float = 0.0
        self._recompute_perception()

    def _recompute_perception(self) -> None:
        self.transformed_jpeg = apply_transforms(self.obs.jpeg, self.transform_cfg)
        new_scene = Scene(self.transformed_jpeg)
        self.frame_distance = round(new_scene.distance(self.scene), 4) if self.scene else 0.0
        self.prev_scene = self.scene
        self.scene = new_scene
        self.player_at = self.scene.player(self.player_colour, self.player_at)
        self.debug_jpeg = render_debug_overlay(
            self.transformed_jpeg,
            self.scene,
            self.transform_cfg,
            pointer=self.inputs.pointer,
        )

    def reset(self) -> dict[str, Any]:
        with self._lock:
            self.inputs = InputState()
            self.scene = None
            self.prev_scene = None
            self.player_at = None
            self.last_action = None
            self.last_option = ""
            self.obs = self.source.reset()
            self._recompute_perception()
            return self.state_dict()

    def update_config(self, data: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if "player_colour" in data:
                self.player_colour = str(data["player_colour"] or "")
            merged = self.transform_cfg.to_dict()
            merged.update(data)
            self.transform_cfg = ImageTransformConfig.from_dict(merged)
            self._recompute_perception()
            return self.state_dict()

    def step_raw(self, action: Action | None = None) -> dict[str, Any]:
        with self._lock:
            self.last_action = action
            self.obs = self.source.step(action)
            self._recompute_perception()
            return self.state_dict()

    def play_option(self, option_line: str) -> dict[str, Any]:
        with self._lock:
            option: Option | None = parse_option(option_line)
            if option is None:
                raise ValueError(f"Invalid option grammar: {option_line!r}")
            assert self.scene is not None
            world = {
                "keys4": movement_keys(self.obs.controls),
                "player": self.player_colour,
                "player_at": self.player_at,
            }
            action = self.inputs.play(option, self.obs.width, self.obs.height, self.scene, world)
            self.last_option = option.label
            self.last_action = action
            self.obs = self.source.step(action)
            self._recompute_perception()
            return self.state_dict()

    def state_dict(self) -> dict[str, Any]:
        assert self.scene is not None
        colour_counts = {k: len(v) for k, v in self.scene.colours().items()}
        options = [opt.label for opt in default_options(self.obs.controls)]
        return {
            "game_id": self.obs.game_id,
            "step_index": self.obs.step_index,
            "width": self.obs.width,
            "height": self.obs.height,
            "score": self.obs.score,
            "done": self.obs.done,
            "controls": self.obs.controls,
            "description": self.obs.description,
            "transform": self.transform_cfg.to_dict(),
            "player_colour": self.player_colour,
            "player_at": self.player_at,
            "perception": {
                "background_bucket": self.scene.background,
                "ink_cells": len(self.scene.ink()),
                "frame_distance": self.frame_distance,
                "salient": self.scene.salient(),
                "colours": colour_counts,
            },
            "inputs": {
                "keys": list(self.inputs.keys),
                "buttons": list(self.inputs.buttons),
                "pointer": self.inputs.pointer,
            },
            "default_options": options,
            "last_option": self.last_option,
            "last_action": self.last_action.to_dict() if self.last_action else None,
        }
