"""Local gaming interface: frame sources, image pipeline, and HTTP debug UI."""

from .frame_source import BuiltInArcadeSource, FolderReplaySource, FrameSource
from .pipeline import InterfacePipeline
from .server import serve

__all__ = [
    "FrameSource",
    "BuiltInArcadeSource",
    "FolderReplaySource",
    "InterfacePipeline",
    "serve",
]
