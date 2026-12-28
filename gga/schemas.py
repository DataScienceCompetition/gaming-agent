"""Shared data contracts passed between stages via loop.py.

Data only: dataclasses and a structural Protocol. No stage logic, no
imports from perception/, model/ or actions/ -- producers set fields,
consumers read them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .protocol import Observation


@runtime_checkable
class SceneLike(Protocol):
    """Structural view of a frame scene, as consumed downstream.

    Implemented by perception's Scene; declared here so gga/ never
    imports perception/. Consumers use only these queries.
    """

    def distance(self, other: Any) -> float: ...
    def ink_match(self, menu: Any) -> float: ...
    def salient(self) -> dict[str, tuple[float, float]]: ...
    def colours(self) -> dict[str, list[tuple[float, float]]]: ...
    def player(self, colour: str | None, previous: tuple[float, float] | None) -> tuple[float, float]: ...
    def nearest(self, colour: str, origin: tuple[float, float], hole: float = 0.0) -> Any: ...


@dataclass
class ProcessedFrame:
    """Output of the feed-forward frame pipeline, passed to tracking / model / refiner."""

    raw: Observation
    jpeg: bytes
    scene: SceneLike
    frame_distance: float = 0.0
    player_colour: str = "green"
    player_at: tuple[float, float] | None = None
    fbox: tuple[int, int, int, int] | None = None
    box: tuple[int, int, int, int] | None = None
    ctl_vnow: np.ndarray | None = None
    screen_key: str | None = None


@dataclass(slots=True)
class Blob:
    """Connected pixel patch; x, y = centre, w, h = size, x0..y1 = box on 0-999 grid."""

    x: int
    y: int
    w: int
    h: int
    n: int
    x0: int
    y0: int
    x1: int
    y1: int
    r: int = 0
    g: int = 0
    b: int = 0
    static: bool = False

    @property
    def rgb(self) -> tuple[int, int, int]:
        return (self.r, self.g, self.b)

    def __repr__(self) -> str:
        return f'({self.x},{self.y} {self.w}x{self.h}{" static" if self.static else ""})'

    def __getitem__(self, k: str | int) -> Any:
        if isinstance(k, str):
            if k not in self.__dataclass_fields__ and k != "rgb":
                raise KeyError(k)
            return getattr(self, k)
        return (self.x, self.y, self.w, self.h)[k]

    def __iter__(self):
        return iter((self.x, self.y))


def make_point(x: float, y: float, w: float = 1, h: float = 1) -> Blob:
    """Construct a point-sized Blob on the 0-999 grid."""
    ix, iy = int(round(float(x))), int(round(float(y)))
    iw, ih = max(1, int(round(float(w)))), max(1, int(round(float(h))))
    return Blob(ix, iy, iw, ih, 1, ix, iy, ix + iw - 1, iy + ih - 1)


@dataclass
class PaletteSummary:
    """Structured colour/motion summary extracted from a controller view."""

    background: tuple[tuple[int, int, int], float] | None = None
    colours: list[tuple[tuple[int, int, int], float, list[Blob]]] = field(default_factory=list)
    moving: list[Blob] = field(default_factory=list)
    moving_colours: list[tuple[tuple[int, int, int], list[Blob]]] = field(default_factory=list)
    has_motion: bool = False


@dataclass
class TrackedFrame:
    """Output of TrackingPipeline, pairing a ProcessedFrame with temporal state."""

    frame: ProcessedFrame
    ctl_state: Any = None
    player_blob: Blob | None = None
    player_hist_len: int = 0
    moves: int = 0
    follow: bool = False
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0)
    palette: PaletteSummary | None = None
