"""The 255-option Drex Max starter action space."""
from __future__ import annotations

from .types import Option

STARTER_KEYS = [
    ["Space"], ["Enter"], ["ArrowLeft"], ["ArrowRight"], ["ArrowUp"], ["ArrowDown"],
    ["w"], ["a"], ["s"], ["d"], ["Shift"], ["Control"], ["Escape"], ["Tab"], ["Backspace"],
    *[[k] for k in "bcefghijklmnopqrtuvxyz0123456789"],
    *[[v, h] for v in ["ArrowUp", "ArrowDown"] for h in ["ArrowLeft", "ArrowRight"]],
    *[[v, h] for v in "ws" for h in "ad"],
    *[[k, "Space"] for k in ["ArrowLeft", "ArrowRight", "a", "d"]],
]
STARTER_GRID = (15, 13)


def starter_options() -> list[Option]:
    """Build the 255-option Drex Max starter action space."""
    cells = [
        ((c + 0.5) / STARTER_GRID[0], (r + 0.5) / STARTER_GRID[1])
        for r in range(STARTER_GRID[1])
        for c in range(STARTER_GRID[0])
    ]
    options = [Option("wait", "wait")]
    options += [Option("hold " + " and ".join(keys), "starter_hold", keys=tuple(keys)) for keys in STARTER_KEYS]
    options += [Option(f"click {x:.0%} {y:.0%}", "starter_click", target=(x, y)) for x, y in cells]
    assert len(options) == 255
    return options
