"""Perception pipeline: Observation -> ProcessedFrame.

Pure pre-model perception stage: transform the raw JPEG, build a Scene,
detect game area (`fbox`/`box`), compute `ctl_view`, and fingerprint.
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image

from gga.protocol import Observation
from gga.schemas import ProcessedFrame

from .config import ImageTransformConfig
from .extractors.fingerprint import screen_key, small_frame
from .extractors.game_area import (
    CROP_MARGIN,
    CROP_MIN_CUT,
    CROP_MIN_SIDE,
    content_box,
)
from .extractors.view import ctl_view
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
        self._union: tuple[float, float, float, float] | None = None
        self._full: bool = False
        self.fbox: tuple[int, int, int, int] | None = None
        self.box: tuple[int, int, int, int] | None = None

    def reset(self) -> None:
        self._prev_scene = None
        self._player_at = None
        self._union = None
        self._full = False
        self.fbox = None
        self.box = None

    def _update_crop(self, frame: Image.Image, W: int, H: int) -> None:
        if not self.config.auto_crop or self._full:
            self.box = self.fbox = None
            return
        b = content_box(frame)
        if b is None:
            self._full = True
            self.box = self.fbox = None
            return
        u = self._union
        self._union = (
            b
            if u is None
            else (min(u[0], b[0]), min(u[1], b[1]), max(u[2], b[2]), max(u[3], b[3]))
        )
        fw, fh = frame.size
        x0, y0, x1, y1 = self._union
        x0, y0 = max(0.0, x0 - CROP_MARGIN * fw), max(0.0, y0 - CROP_MARGIN * fh)
        x1, y1 = min(float(fw), x1 + CROP_MARGIN * fw), min(float(fh), y1 + CROP_MARGIN * fh)
        if (
            x1 - x0 < CROP_MIN_SIDE * fw
            or y1 - y0 < CROP_MIN_SIDE * fh
            or (x1 - x0) * (y1 - y0) > (1 - CROP_MIN_CUT) * fw * fh
        ):
            self.box = self.fbox = None
            return
        self.fbox = (int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1)))
        sx, sy = W / fw, H / fh
        self.box = (
            int(round(x0 * sx)),
            int(round(y0 * sy)),
            int(round(x1 * sx)),
            int(round(y1 * sy)),
        )

    def process(self, obs: Observation) -> ProcessedFrame:
        transformed = apply_transforms(obs.jpeg, self.config)
        scene = Scene(transformed)
        distance = round(scene.distance(self._prev_scene), 4) if self._prev_scene else 0.0
        self._player_at = scene.player(self.player_colour, self._player_at)
        self._prev_scene = scene

        raw_img = Image.open(io.BytesIO(transformed)).convert("RGB")
        self._update_crop(raw_img, obs.width, obs.height)

        ctl_vnow: np.ndarray | None = ctl_view(raw_img, self.fbox) if self.config.ctl_enabled else None
        skey = screen_key(small_frame(raw_img))

        return ProcessedFrame(
            raw=obs,
            jpeg=transformed,
            scene=scene,
            frame_distance=distance,
            player_colour=self.player_colour,
            player_at=self._player_at,
            fbox=self.fbox,
            box=self.box,
            ctl_vnow=ctl_vnow,
            screen_key=skey,
        )
