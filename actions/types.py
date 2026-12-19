"""Core action data types and grammar constants."""
from __future__ import annotations

from dataclasses import dataclass, field

MAX_OPTIONS = 16
REGIONS = {
    "top-left": (1 / 6, 1 / 6), "top": (1 / 2, 1 / 6), "top-right": (5 / 6, 1 / 6),
    "left": (1 / 6, 1 / 2), "center": (1 / 2, 1 / 2), "right": (5 / 6, 1 / 2),
    "bottom-left": (1 / 6, 5 / 6), "bottom": (1 / 2, 5 / 6), "bottom-right": (5 / 6, 5 / 6),
}
SALIENT = ("salient-near", "salient-big")
MOUSE_KINDS = ("aim", "fire", "click")


@dataclass(frozen=True)
class Option:
    label: str
    kind: str
    keys: tuple[str, ...] = ()
    target: object = None
    note: str = ""


@dataclass
class Plan:
    goal: str
    options: list[Option]
    source: str
    latency_s: float = 0.0
    raw: str = ""
    rejected: list[str] = field(default_factory=list)
    screen: str = ""
    phase: str = ""
    player: str = ""
    targets: dict = field(default_factory=dict)
