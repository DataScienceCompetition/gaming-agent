"""GGA protocol types and key normalization helpers.

Mirrors `gga.protocol` from the Kaggle Generalist Gaming Agent harness so
perception, action, and interface modules run identically locally or on Kaggle.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


NAMED_KEYS: frozenset[str] = frozenset({
    "Space", "Enter", "Escape", "Tab", "Backspace",
    "Shift", "Control", "Alt", "Meta",
    "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown",
})

_KEY_ALIASES: dict[str, str] = {
    "space": "Space",
    "spacebar": "Space",
    " ": "Space",
    "enter": "Enter",
    "return": "Enter",
    "esc": "Escape",
    "escape": "Escape",
    "tab": "Tab",
    "backspace": "Backspace",
    "shift": "Shift",
    "ctrl": "Control",
    "control": "Control",
    "alt": "Alt",
    "meta": "Meta",
    "left": "ArrowLeft",
    "arrowleft": "ArrowLeft",
    "right": "ArrowRight",
    "arrowright": "ArrowRight",
    "up": "ArrowUp",
    "arrowup": "ArrowUp",
    "down": "ArrowDown",
    "arrowdown": "ArrowDown",
}


def normalize_key(key: str) -> str:
    """Normalize a key name to the GGA harness canonical form."""
    cleaned = (key or "").strip()
    if not cleaned:
        return ""
    alias = _KEY_ALIASES.get(cleaned.lower())
    if alias:
        return alias
    if len(cleaned) == 1:
        return cleaned.lower()
    return cleaned


def valid_key(key: str) -> bool:
    """Return True if `key` is a valid GGA named key or single printable character."""
    if not key:
        return False
    if key in NAMED_KEYS:
        return True
    return len(key) == 1 and key.isprintable() and not key.isspace()


@dataclass
class Action:
    """Action sent back to the GGA game harness."""
    kind: str
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "params": self.params}


@dataclass
class Observation:
    """Single step observation from the GGA game harness."""
    jpeg: bytes
    width: int
    height: int
    controls: str = ""
    description: str = ""
    game_id: str = "local"
    step_index: int = 0
    elapsed_s: float = 0.0
    score: float = 0.0
    done: bool = False
