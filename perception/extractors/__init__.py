"""Feature extractors over frame/grid data.

Currently only stateless pixel classification (``colour_name``). ``Scene``'s
stateful queries (``colours``, ``player``, ``nearest``, ``salient``,
``signature``/``distance``) stay on ``Scene`` for now; move them here when a
card splits them out, rather than during a rename.
"""
from .colours import colour_name

__all__ = ["colour_name"]
