"""Perception data schemas: the shapes passed between pipeline stages."""
from __future__ import annotations

from dataclasses import dataclass

from gga.protocol import Observation

from .scene import Scene


@dataclass
class ProcessedFrame:
    """Output of the perception pipeline, passed to model & output refiner."""

    raw: Observation
    jpeg: bytes
    scene: Scene
    frame_distance: float = 0.0
    player_colour: str = "green"
    player_at: tuple[float, float] | None = None
