"""Tracking configuration: parameters for multi-step object & player tracking."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class TrackingConfig:
    """Parameters for temporal object tracking and CtlState construction."""

    enabled: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> TrackingConfig:
        valid = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)
