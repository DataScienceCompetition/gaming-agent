"""Feed-forward, stateless frame perception (pre-model)."""

from .config import ImageTransformConfig
from .extractors import (
    CROP,
    CROP_MARGIN,
    CROP_MIN_CUT,
    CROP_MIN_SIDE,
    CROP_TOL,
    CTL_SIDE,
    IMG_SIDE,
    UPSCALE_TO,
    colour_name,
    content_box,
    crop_scale_img,
    ctl_view,
    extract_colours,
    extract_salient,
    nearest_cell,
    screen_key,
    small_frame,
    track_player,
)
from .pipeline import Pipeline
from .scene import (
    CENTRE_HOLE,
    COLOURS,
    GRID,
    INK_SHARE,
    MIN_INK,
    PLAYER_HOLE,
    RARE_SHARE,
    Scene,
)
from gga.schemas import ProcessedFrame

from .transforms import apply_transforms

__all__ = [
    "CENTRE_HOLE",
    "COLOURS",
    "CROP",
    "CROP_MARGIN",
    "CROP_MIN_CUT",
    "CROP_MIN_SIDE",
    "CROP_TOL",
    "CTL_SIDE",
    "GRID",
    "IMG_SIDE",
    "INK_SHARE",
    "ImageTransformConfig",
    "MIN_INK",
    "PLAYER_HOLE",
    "Pipeline",
    "ProcessedFrame",
    "RARE_SHARE",
    "Scene",
    "UPSCALE_TO",
    "apply_transforms",
    "colour_name",
    "content_box",
    "crop_scale_img",
    "ctl_view",
    "extract_colours",
    "extract_salient",
    "nearest_cell",
    "screen_key",
    "small_frame",
    "track_player",
]
