"""Top-level agent loop:

    interface -> perception (Pipeline) -> tracking (TrackingPipeline) -> model -> actions (refiner) -> interface
"""
from __future__ import annotations

import argparse

from actions import ActionRefiner
from gga.schemas import TrackedFrame
from interface import BuiltInArcadeSource, FolderReplaySource, GameInterface
from model import AgentModel, HeuristicBaselineModel
from perception import Pipeline
from perception.tracking import TrackingPipeline


def run_episode(
    env: GameInterface,
    pipeline: Pipeline,
    model: AgentModel,
    refiner: ActionRefiner,
    max_steps: int = 100,
    tracking: TrackingPipeline | None = None,
) -> dict:
    """Run one episode through the pipeline and return summary stats."""
    pipeline.reset()
    if tracking is not None:
        tracking.reset()
    model.reset()
    refiner.reset()

    obs = env.reset()
    steps = 0
    last_cmd: str | None = None
    for _ in range(max_steps):
        if obs.done:
            break
        features = pipeline.process(obs)
        tracked = tracking.process(features, cmd=last_cmd) if tracking is not None else TrackedFrame(frame=features)
        raw_out = model.predict(tracked)
        last_cmd = raw_out if isinstance(raw_out, str) else None
        action = refiner.refine(raw_out, tracked.frame)
        obs = env.step(action)
        steps += 1

    return {
        "game_id": obs.game_id,
        "steps": steps,
        "score": obs.score,
        "done": obs.done,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the GGA agent loop.")
    parser.add_argument("--steps", type=int, default=60, help="Max steps per episode")
    parser.add_argument("--replay", default="", help="Optional folder of .png/.jpg frames")
    args = parser.parse_args()

    source = FolderReplaySource(args.replay) if args.replay else BuiltInArcadeSource()
    summary = run_episode(
        env=GameInterface(source),
        pipeline=Pipeline(),
        tracking=TrackingPipeline(),
        model=HeuristicBaselineModel(),
        refiner=ActionRefiner(),
        max_steps=args.steps,
    )
    print(summary)


if __name__ == "__main__":
    main()
