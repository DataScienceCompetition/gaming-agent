"""Shared contracts for the GGA agent: protocol, data schemas, and vocabulary."""

from .protocol import NAMED_KEYS, Action, Observation, normalize_key, valid_key
from .schemas import (
    Blob,
    PaletteSummary,
    ProcessedFrame,
    SceneLike,
    TrackedFrame,
    make_point,
)
from .vocab import COLOURS, PLAYER_HOLE

__all__ = [
    "Action",
    "Blob",
    "COLOURS",
    "NAMED_KEYS",
    "Observation",
    "PLAYER_HOLE",
    "PaletteSummary",
    "ProcessedFrame",
    "SceneLike",
    "TrackedFrame",
    "make_point",
    "normalize_key",
    "valid_key",
]
