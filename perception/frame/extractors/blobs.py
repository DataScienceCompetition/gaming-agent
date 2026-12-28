"""Connected-component blobs of rare cells, as salient frame positions."""
from __future__ import annotations


def _blobs(wanted: list[bool], cols: int, rows: int) -> list[tuple[int, float, float]]:
    blobs, seen = [], set()
    for start in range(len(wanted)):
        if not wanted[start] or start in seen:
            continue
        stack, cells = [start], []
        seen.add(start)
        while stack:
            cell = stack.pop()
            cells.append(cell)
            x, y = cell % cols, cell // cols
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                neighbour = ny * cols + nx
                if 0 <= nx < cols and 0 <= ny < rows and wanted[neighbour] and neighbour not in seen:
                    seen.add(neighbour)
                    stack.append(neighbour)
        blobs.append(
            (
                len(cells),
                sum(c % cols + 0.5 for c in cells) / len(cells) / cols,
                sum(c // cols + 0.5 for c in cells) / len(cells) / rows,
            )
        )
    return blobs


def extract_salient(
    buckets: list[tuple[int, int, int]],
    counts: dict[tuple[int, int, int], int],
    cols: int,
    rows: int,
    rare_share: float,
    centre_hole: float,
) -> dict[str, tuple[float, float]]:
    """{'salient-big': (x, y), 'salient-near': (x, y)} as frame fractions."""
    limit = rare_share * len(buckets)
    blobs = _blobs([counts[b] < limit for b in buckets], cols, rows)
    out: dict[str, tuple[float, float]] = {}
    if blobs:
        out["salient-big"] = max(blobs)[1:]
        away = [(((x - 0.5) ** 2 + (y - 0.5) ** 2) ** 0.5, x, y) for _, x, y in blobs]
        away = [blob for blob in away if blob[0] >= centre_hole]
        if away:
            out["salient-near"] = min(away)[1:]
    return out
