"""Top-level 5-stage agent loop:

    interface -> perception (middleware) -> model -> actions (refiner) -> interface
"""
from __future__ import annotations

import argparse

from actions import ActionRefiner
from interface import BuiltInArcadeSource, FolderReplaySource, GameInterface
from model import AgentModel, HeuristicBaselineModel
from perception import ImageMiddleware


def run_episode(
    env: GameInterface,
    middleware: ImageMiddleware,
    model: AgentModel,
    refiner: ActionRefiner,
    max_steps: int = 100,
) -> dict:
    """Run one episode through the 5-stage pipeline and return summary stats."""
    middleware.reset()
    model.reset()
    refiner.reset()

    obs = env.reset()
    steps = 0
    for _ in range(max_steps):
        if obs.done:
            break
        features = middleware.process(obs)
        raw_out = model.predict(features)
        action = refiner.refine(raw_out, features)
        obs = env.step(action)
        steps += 1

    return {
        "game_id": obs.game_id,
        "steps": steps,
        "score": obs.score,
        "done": obs.done,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the 5-stage GGA agent loop.")
    parser.add_argument("--steps", type=int, default=60, help="Max steps per episode")
    parser.add_argument("--replay", default="", help="Optional folder of .png/.jpg frames")
    args = parser.parse_args()

    source = FolderReplaySource(args.replay) if args.replay else BuiltInArcadeSource()
    summary = run_episode(
        env=GameInterface(source),
        middleware=ImageMiddleware(),
        model=HeuristicBaselineModel(),
        refiner=ActionRefiner(),
        max_steps=args.steps,
    )
    print(summary)


if __name__ == "__main__":
    main()
