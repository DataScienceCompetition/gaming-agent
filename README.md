# Gaming Agent — 5-Stage Architecture

Neatly isolated workspace adapted from the GGA Kaggle notebooks (`o1_perception.py`, `o1_actions.py`, `gga.protocol`) using the **Environment + Wrappers** pattern.

## Architecture

```text
interface/ (Observation out)
   ↓
perception/ (Pipeline: raw JPEG -> ProcessedFrame + Scene)
   ↓
model/      (AgentModel: ProcessedFrame -> raw decision)
   ↓
actions/    (ActionRefiner: raw decision -> gga.protocol.Action)
   ↓
interface/ (Action in -> next Observation)
```

## Structure

- `gga/protocol.py` — Shared data contracts (`Observation`, `Action`, key helpers) matching Kaggle's `gga.protocol`.
- `interface/` — Pure environment boundary (`GameInterface`, `FrameSource`, optional HTTP server). **Zero** imports from `perception/`, `model/`, or `actions/`.
- `perception/` — Perception pipeline (`Pipeline`, `ProcessedFrame`, `pipeline.py`, `schemas.py`, `config.py`, `transforms.py`, `scene.py`, `extractors/`).
- `model/` — Pluggable policy/model stage (`AgentModel` protocol + `HeuristicBaselineModel`).
- `actions/` — Output refinement (`ActionRefiner`, `InputState`, `parser.py`, `heuristics.py`, `starter.py`, `types.py`).
- `loop.py` — Top-level runner wiring the 5 stages together.
- `run_interface.py` — Standalone HTTP viewer/console for the pure `GameInterface`.
- `docs/perception/code-debt.md` — Open debt card: ported functions with no live caller yet (awaiting the model implementation).

## Quick Start

Run the 5-stage agent loop:
```bash
python3 loop.py --steps 60
```

Run the standalone pure interface UI:
```bash
python3 run_interface.py --port 8765
```
