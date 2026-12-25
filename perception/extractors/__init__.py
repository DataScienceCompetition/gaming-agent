"""Feature extractors over frame/grid data.

Stateless helpers over `Scene`'s grid data (`pixels`, `buckets`, counts):
`colour_name`/`extract_colours` (colour classification), `extract_salient`
(rare-cell blobs), and `track_player`/`nearest_cell` (position queries).
`Scene`'s identity — `signature`/`distance` and `ink`/`ink_match` — stays on
`Scene`, since those define a frame for comparison rather than extracting
features from one.
"""
from .blobs import extract_salient
from .colours import colour_name, extract_colours
from .positions import nearest_cell, track_player

__all__ = [
    "colour_name",
    "extract_colours",
    "extract_salient",
    "nearest_cell",
    "track_player",
]
