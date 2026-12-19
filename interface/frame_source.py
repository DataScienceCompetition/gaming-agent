"""Pluggable frame sources for the local gaming interface.

Swap `BuiltInArcadeSource` for `FolderReplaySource` (or a future Playwright/browser
capture source) without changing perception, actions, or the web UI.
"""
from __future__ import annotations

import io
import math
import random
import time
from abc import ABC, abstractmethod
from pathlib import Path

from PIL import Image, ImageDraw

from gga.protocol import Action, Observation


class FrameSource(ABC):
    """Abstract source of GGA Observations."""

    @abstractmethod
    def reset(self) -> Observation:
        """Reset the game/replay to step 0 and return the initial Observation."""

    @abstractmethod
    def step(self, action: Action | None = None) -> Observation:
        """Advance one step with an optional Action and return the next Observation."""


class BuiltInArcadeSource(FrameSource):
    """Self-contained 640x360 arcade game rendered to JPEG frames.

    Includes a title/menu screen (dismissed by Space/Enter or clicking PLAY)
    and a live arena with a green player, cyan gems, and red hazards—ideal for
    testing `Scene` perception, `toward`/`away` grammar, and image transforms.
    """

    WIDTH = 640
    HEIGHT = 360
    CONTROLS = (
        "Press Space or click PLAY to start. "
        "Use Arrow keys or WASD to move. "
        "Collect cyan gems, avoid red hazards."
    )

    def __init__(self, seed: int = 42) -> None:
        self._seed = seed
        self._rng = random.Random(seed)
        self._start_time = time.time()
        self.reset()

    def reset(self) -> Observation:
        self._rng = random.Random(self._seed)
        self._start_time = time.time()
        self.phase = "menu"  # "menu" | "play" | "gameover"
        self.step_index = 0
        self.score = 0.0
        self.player_x = 0.5
        self.player_y = 0.5
        self.gems = [self._spawn_point() for _ in range(4)]
        self.hazards = [
            (*self._spawn_point(), self._rng.choice([-1, 1]) * 0.012, self._rng.choice([-1, 1]) * 0.010)
            for _ in range(3)
        ]
        self.last_pointer: tuple[int, int] | None = None
        return self._observe()

    def _spawn_point(self) -> tuple[float, float]:
        for _ in range(20):
            x = self._rng.uniform(0.10, 0.90)
            y = self._rng.uniform(0.16, 0.88)
            if math.hypot(x - 0.5, y - 0.5) > 0.16:
                return (x, y)
        return (0.2, 0.2)

    def _extract_keys_and_clicks(self, action: Action | None) -> tuple[set[str], list[tuple[int, int]]]:
        keys: set[str] = set()
        clicks: list[tuple[int, int]] = []
        if action is None:
            return keys, clicks
        if action.kind == "click":
            clicks.append((int(action.params.get("x", 0)), int(action.params.get("y", 0))))
        elif action.kind == "sequence":
            for st in action.params.get("steps", []):
                keys.update(st.get("keys", []))
                if "left" in st.get("buttons", []) and "x" in st and "y" in st:
                    clicks.append((int(st["x"]), int(st["y"])))
                if "x" in st and "y" in st:
                    self.last_pointer = (int(st["x"]), int(st["y"]))
        return keys, clicks

    def step(self, action: Action | None = None) -> Observation:
        self.step_index += 1
        keys, clicks = self._extract_keys_and_clicks(action)

        if self.phase in ("menu", "gameover"):
            clicked_play = any(220 <= x <= 420 and 200 <= y <= 265 for x, y in clicks)
            if "Space" in keys or "Enter" in keys or clicked_play:
                if self.phase == "gameover":
                    self.reset()
                self.phase = "play"
            return self._observe()

        dx = dy = 0.0
        speed = 0.025
        if "ArrowLeft" in keys or "a" in keys:
            dx -= speed
        if "ArrowRight" in keys or "d" in keys:
            dx += speed
        if "ArrowUp" in keys or "w" in keys:
            dy -= speed
        if "ArrowDown" in keys or "s" in keys:
            dy += speed
        self.player_x = max(0.05, min(0.95, self.player_x + dx))
        self.player_y = max(0.12, min(0.93, self.player_y + dy))

        # Move hazards & bounce off arena walls
        new_hazards = []
        for hx, hy, vx, vy in self.hazards:
            nx, ny = hx + vx, hy + vy
            if nx < 0.05 or nx > 0.95:
                vx = -vx
                nx = max(0.05, min(0.95, nx))
            if ny < 0.12 or ny > 0.93:
                vy = -vy
                ny = max(0.12, min(0.93, ny))
            new_hazards.append((nx, ny, vx, vy))
        self.hazards = new_hazards

        # Collect gems
        remaining_gems = []
        for gx, gy in self.gems:
            if math.hypot(self.player_x - gx, self.player_y - gy) < 0.055:
                self.score += 10.0
                remaining_gems.append(self._spawn_point())
            else:
                remaining_gems.append((gx, gy))
        self.gems = remaining_gems

        # Hazard collision
        for hx, hy, _, _ in self.hazards:
            if math.hypot(self.player_x - hx, self.player_y - hy) < 0.048:
                self.phase = "gameover"
                break

        return self._observe()

    def _observe(self) -> Observation:
        w, h = self.WIDTH, self.HEIGHT
        img = Image.new("RGB", (w, h), (18, 22, 32))
        draw = ImageDraw.Draw(img)

        # Arena border + HUD bar
        draw.rectangle([0, 0, w, 34], fill=(28, 34, 48))
        draw.rectangle([14, 40, w - 14, h - 14], outline=(65, 80, 110), width=2)
        draw.text((20, 10), f"GGA LOCAL ARENA   SCORE: {int(self.score)}   STEP: {self.step_index}", fill=(230, 238, 250))

        if self.phase == "menu":
            draw.rectangle([140, 88, 500, 165], fill=(32, 42, 64), outline=(100, 160, 255), width=2)
            draw.text((215, 115), "GGA TEST ARENA", fill=(255, 255, 255))
            draw.rectangle([220, 200, 420, 265], fill=(40, 160, 110), outline=(160, 255, 210), width=2)
            draw.text((275, 226), "PLAY (SPACE)", fill=(255, 255, 255))
        else:
            # Gems (cyan)
            for gx, gy in self.gems:
                px, py = int(gx * w), int(gy * h)
                draw.ellipse([px - 10, py - 10, px + 10, py + 10], fill=(40, 230, 240), outline=(210, 255, 255), width=2)
            # Hazards (red)
            for hx, hy, _, _ in self.hazards:
                px, py = int(hx * w), int(hy * h)
                draw.rectangle([px - 11, py - 11, px + 11, py + 11], fill=(235, 55, 65), outline=(255, 190, 190), width=2)
            # Player (green)
            px, py = int(self.player_x * w), int(self.player_y * h)
            draw.ellipse([px - 13, py - 13, px + 13, py + 13], fill=(55, 225, 95), outline=(220, 255, 225), width=2)

            if self.phase == "gameover":
                draw.rectangle([170, 120, 470, 240], fill=(45, 20, 28), outline=(255, 90, 100), width=2)
                draw.text((270, 145), "GAME OVER", fill=(255, 210, 210))
                draw.rectangle([220, 200, 420, 255], fill=(40, 140, 200), outline=(200, 240, 255), width=2)
                draw.text((255, 220), "RETRY (SPACE)", fill=(255, 255, 255))

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        return Observation(
            jpeg=buf.getvalue(),
            width=w,
            height=h,
            controls=self.CONTROLS,
            description="Local arcade testbed for GGA perception & actions",
            game_id="built_in_arcade",
            step_index=self.step_index,
            elapsed_s=round(time.time() - self._start_time, 3),
            score=self.score,
            done=(self.phase == "gameover"),
        )


class FolderReplaySource(FrameSource):
    """Steps through a directory of `.png`/`.jpg` frames for offline image experiments."""

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        self.files = sorted(
            p for p in self.folder.iterdir()
            if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        )
        if not self.files:
            raise FileNotFoundError(f"No image frames found in {self.folder}")
        self.index = 0

    def reset(self) -> Observation:
        self.index = 0
        return self._observe()

    def step(self, action: Action | None = None) -> Observation:
        self.index = (self.index + 1) % len(self.files)
        return self._observe()

    def _observe(self) -> Observation:
        path = self.files[self.index]
        img = Image.open(path).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=90)
        return Observation(
            jpeg=buf.getvalue(),
            width=img.width,
            height=img.height,
            controls="Replay mode: inspecting recorded frames.",
            description=f"Replay frame: {path.name}",
            game_id=f"replay:{self.folder.name}",
            step_index=self.index,
        )
