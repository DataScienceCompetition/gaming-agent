"""Stateful key/mouse channel manager translating Option -> gga.protocol.Action."""
from __future__ import annotations

from gga.protocol import Action
from gga.schemas import SceneLike
from gga.vocab import PLAYER_HOLE

from .types import Option

TOUCH = 0.025
AXIS_SHARE = 0.4


def direction_keys(dx: float, dy: float, keys4: tuple[str, str, str, str]) -> list[str]:
    """Return direction keys for a move along (dx, dy); keys4 is (left, right, up, down)."""
    length = (dx * dx + dy * dy) ** 0.5
    if length < TOUCH:
        return []
    left, right, up, down = keys4
    out = []
    if abs(dx) >= AXIS_SHARE * length:
        out.append(right if dx > 0 else left)
    if abs(dy) >= AXIS_SHARE * length:
        out.append(down if dy > 0 else up)
    return out


class InputState:
    """Tracks held keys, mouse buttons, and pointer position across steps."""

    def __init__(self) -> None:
        self.keys: list[str] = []
        self.buttons: list[str] = []
        self.pointer: tuple[float, float] | None = None

    def _step(
        self,
        width: int,
        height: int,
        duration_ms: int,
        keys: list[str] | None = None,
        buttons: list[str] | None = None,
    ) -> dict:
        step = {
            "keys": list(self.keys if keys is None else keys),
            "buttons": list(self.buttons if buttons is None else buttons),
            "duration_ms": duration_ms,
        }
        if self.pointer is not None:
            step["x"] = round(self.pointer[0] * (width - 1))
            step["y"] = round(self.pointer[1] * (height - 1))
        return step

    def play(self, option: Option, width: int, height: int, scene: SceneLike, world: dict) -> Action:
        """Convert an Option into a GGA harness Action using current Scene & world state."""
        kind = option.kind
        if kind == "wait":
            self.keys, self.buttons = [], []
            return Action("wait", {"duration_ms": 1, "release_inputs": True})
        if kind == "starter_hold":
            self.keys, self.buttons = list(option.keys), []
            return Action("sequence", {
                "steps": [
                    {"keys": [], "duration_ms": 50},
                    {"keys": list(option.keys), "duration_ms": 0},
                ]
            })
        if kind == "starter_click":
            x, y = option.target  # type: ignore[misc]
            return Action("click", {"x": round(x * (width - 1)), "y": round(y * (height - 1))})
        if kind == "hold":
            self.keys = list(option.keys)
            return Action("sequence", {"steps": [self._step(width, height, 0)]})
        if kind in ("toward", "away"):
            found = scene.nearest(
                option.target,  # type: ignore[arg-type]
                world.get("player_at") or (0.5, 0.5),
                PLAYER_HOLE if option.target == world.get("player") else 0.0,
            )
            if found is not None:
                sign = 1 if kind == "toward" else -1
                dx, dy = sign * found[1] * width, sign * found[2] * height
                scale = max(width, height)
                if kind == "away":
                    scale = ((dx * dx + dy * dy) ** 0.5) or 1.0
                    dx = dx or (scale if dy == 0 else 0.0)
                self.keys = direction_keys(dx / scale, dy / scale, world["keys4"])
            return Action("sequence", {"steps": [self._step(width, height, 0)]})
        if kind == "tap":
            key = option.keys[0]
            others = [k for k in self.keys if k != key]
            steps = [self._step(width, height, 100, keys=others + [key])]
            if key in self.keys:
                steps.insert(0, self._step(width, height, 50, keys=others))
            self.keys = others
            return Action("sequence", {"steps": steps + [self._step(width, height, 0)]})

        target = option.target
        if isinstance(target, str):
            target = scene.salient().get(target)
        if target is not None:
            x, y = target  # type: ignore[misc]
            self.pointer = (min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0))
        elif self.pointer is None:
            self.pointer = (0.5, 0.5)

        if kind == "aim":
            self.buttons = []
            return Action("sequence", {"steps": [self._step(width, height, 0)]})
        if kind == "fire":
            self.buttons = ["left"]
            return Action("sequence", {"steps": [self._step(width, height, 0)]})
        if kind == "click":
            self.buttons = []
            return Action("sequence", {
                "steps": [
                    self._step(width, height, 50),
                    self._step(width, height, 100, buttons=["left"]),
                    self._step(width, height, 0),
                ]
            })
        raise ValueError(f"unknown option kind {kind!r}")
