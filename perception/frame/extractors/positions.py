"""Position queries over a colour->cells mapping."""
from __future__ import annotations


def track_player(
    colours: dict[str, list[tuple[float, float]]],
    colour: str | None,
    previous: tuple[float, float] | None,
) -> tuple[float, float]:
    """The player's position: the cell of `colour` nearest where it was."""
    anchor = previous or (0.5, 0.5)
    cells = colours.get(colour) if colour else None
    if not cells:
        return anchor
    near = min(cells, key=lambda c: (c[0] - anchor[0]) ** 2 + (c[1] - anchor[1]) ** 2)
    group = [c for c in cells if abs(c[0] - near[0]) < 0.04 and abs(c[1] - near[1]) < 0.06]
    return (sum(c[0] for c in group) / len(group), sum(c[1] for c in group) / len(group))


def nearest_cell(
    cells: list[tuple[float, float]] | None,
    origin: tuple[float, float],
    hole: float = 0.0,
):
    """(distance, dx, dy) from `origin` to nearest cell, or None."""
    if cells and hole:
        cells = [c for c in cells if (c[0] - origin[0]) ** 2 + (c[1] - origin[1]) ** 2 >= hole * hole]
    if not cells:
        return None
    x, y = min(cells, key=lambda c: (c[0] - origin[0]) ** 2 + (c[1] - origin[1]) ** 2)
    dx, dy = x - origin[0], y - origin[1]
    return ((dx * dx + dy * dy) ** 0.5, dx, dy)
