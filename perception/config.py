"""Perception configuration: parameters for frame preprocessing."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class ImageTransformConfig:
    """Parameters for preprocessing raw game frames before perception."""

    crop_top: float = 0.0
    crop_bottom: float = 0.0
    crop_left: float = 0.0
    crop_right: float = 0.0
    contrast: float = 1.0
    grayscale: bool = False
    quantize_colors: int = 0  # 0 disables quantization
    show_grid: bool = True
    show_salient: bool = True
    highlight_colour: str = ""  # e.g. "cyan", "red", or ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> ImageTransformConfig:
        valid = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)
