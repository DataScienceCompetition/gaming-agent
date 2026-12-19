"""CLI entrypoint for the pure local GGA gaming interface."""
from __future__ import annotations

import argparse

from interface import BuiltInArcadeSource, FolderReplaySource, GameInterface, serve


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the pure local GGA gaming interface.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--replay", default="", help="Optional folder of .png/.jpg frames to replay")
    args = parser.parse_args()

    source = FolderReplaySource(args.replay) if args.replay else BuiltInArcadeSource()
    env = GameInterface(source)
    serve(env, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
