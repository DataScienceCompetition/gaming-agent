"""Local gaming interface: pure FrameSource -> Observation/Action boundary + HTTP server."""

from .env import GameInterface
from .frame_source import BuiltInArcadeSource, FolderReplaySource, FrameSource
from .server import serve

__all__ = [
    "FrameSource",
    "BuiltInArcadeSource",
    "FolderReplaySource",
    "GameInterface",
    "serve",
]
