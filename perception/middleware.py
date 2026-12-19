"""Image middleware (ObservationWrapper): Observation -> ProcessedFrame."""
from __future__ import annotations

from dataclasses import dataclass

from gga.protocol import Observation

from .scene import Scene
from .transforms import ImageTransformConfig, apply_transforms


@dataclass
class ProcessedFrame:
    """Output of the image middleware stage passed to model & output refiner."""

    raw: Observation
    jpeg: bytes
    scene: Scene
    frame_distance: float = 0.0
    player_colour: str = "green"
    player_at: tuple[float, float] | None = None


class ImageMiddleware:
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
