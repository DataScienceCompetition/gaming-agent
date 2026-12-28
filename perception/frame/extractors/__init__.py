"""Stateless feature extractors used by `perception/frame` (`Scene` + `Pipeline`)."""
from .blobs import extract_salient
from .colours import colour_name, extract_colours
from .fingerprint import screen_key, small_frame
from .game_area import (
    CROP,
    CROP_MARGIN,
    CROP_MIN_CUT,
    CROP_MIN_SIDE,
    CROP_TOL,
    IMG_SIDE,
    UPSCALE_TO,
    content_box,
    crop_scale_img,
)
from .positions import nearest_cell, track_player
from .view import CTL_SIDE, ctl_view

__all__ = [
    "CROP",
    "CROP_MARGIN",
    "CROP_MIN_CUT",
    "CROP_MIN_SIDE",
    "CROP_TOL",
    "CTL_SIDE",
    "IMG_SIDE",
    "UPSCALE_TO",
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
