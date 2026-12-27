"""Tracking data schemas: temporal state built from ProcessedFrame + previous action."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..frame.schemas import Blob, ProcessedFrame

if TYPE_CHECKING:
    from .ctl_state import CtlState


@dataclass
class TrackedFrame:
    """Output of TrackingPipeline, pairing a ProcessedFrame with temporal CtlState."""

    frame: ProcessedFrame
    ctl_state: CtlState | None = None
    player_blob: Blob | None = None
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0)
