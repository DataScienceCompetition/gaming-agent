"""Perception data schemas: the shapes passed between pipeline stages."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image

from gga.protocol import Observation

if TYPE_CHECKING:
    from .ctl_state import CtlState
    from .scene import Scene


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
class ProcessedFrame:
    """Output of the perception pipeline, passed to model & output refiner."""

    raw: Observation
    jpeg: bytes
    scene: Scene
    frame_distance: float = 0.0
    player_colour: str = "green"
    player_at: tuple[float, float] | None = None
    fbox: tuple[int, int, int, int] | None = None
    box: tuple[int, int, int, int] | None = None
    ctl_vnow: np.ndarray | None = None
    ctl_state: CtlState | None = None
    diff_image: Image.Image | None = None
    screen_key: str | None = None
