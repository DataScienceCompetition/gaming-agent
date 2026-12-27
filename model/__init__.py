"""Model / policy stage: ProcessedFrame -> raw model decision."""

from .base import AgentModel, HeuristicBaselineModel
from .presentation import (
    DIFF_EPS,
    DIFF_MIN_SHARE,
    V34_CTL_V2,
    ctl_palette,
    describe_player,
    diff_images,
)

__all__ = [
    "AgentModel",
    "DIFF_EPS",
    "DIFF_MIN_SHARE",
    "HeuristicBaselineModel",
    "V34_CTL_V2",
    "ctl_palette",
    "describe_player",
    "diff_images",
]
