"""Model / policy stage: ProcessedFrame / TrackedFrame -> raw model decision."""

from .base import AgentModel, HeuristicBaselineModel
from .presentation import (
    DIFF_EPS,
    DIFF_MIN_SHARE,
    describe_player,
    diff_images,
    format_palette,
)

__all__ = [
    "AgentModel",
    "DIFF_EPS",
    "DIFF_MIN_SHARE",
    "HeuristicBaselineModel",
    "describe_player",
    "diff_images",
    "format_palette",
]
