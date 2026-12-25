"""Perception pipeline: Observation -> ProcessedFrame.

Single entry point for the perception stage: transform the raw JPEG,
build a Scene from it, track frame distance and player position.
"""
from __future__ import annotations

from gga.protocol import Observation

from .config import ImageTransformConfig
from .schemas import ProcessedFrame
from .scene import Scene
from .transforms import apply_transforms


class Pipeline:
    """Transforms raw Observation screenshots into ProcessedFrame features."""

    def __init__(
        self,
        config: ImageTransformConfig | None = None,
        player_colour: str = "green",
    ) -> None:
        self.config = config or ImageTransformConfig()
        self.player_colour = player_colour
        self._prev_scene: Scene | None = None
        self._player_at: tuple[float, float] | None = None

    def reset(self) -> None:
        self._prev_scene = None
        self._player_at = None

    def process(self, obs: Observation) -> ProcessedFrame:
        transformed = apply_transforms(obs.jpeg, self.config)
        scene = Scene(transformed)
        distance = round(scene.distance(self._prev_scene), 4) if self._prev_scene else 0.0
        self._player_at = scene.player(self.player_colour, self._player_at)
        self._prev_scene = scene
        return ProcessedFrame(
            raw=obs,
            jpeg=transformed,
            scene=scene,
            frame_distance=distance,
            player_colour=self.player_colour,
            player_at=self._player_at,
        )
