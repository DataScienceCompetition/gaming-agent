"""Shared vocabulary: constants defined once, used by more than one stage.

Only constants, no behaviour. Perception produces them, actions consume
them; neither stage imports the other's code for these.
"""
from __future__ import annotations

COLOURS = ("red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink", "white", "black")
"""Colour names shared by perception (Scene) and the action grammar parser."""

PLAYER_HOLE = 0.06
"""Exclusion radius for nearest-colour queries targeting the player."""
