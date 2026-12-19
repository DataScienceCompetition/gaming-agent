# Gaming Agent — Modular Interface & Perception

Neatly separated local workspace rebuilt from the GGA Kaggle notebooks (`o1_perception.py`, `o1_actions.py`, `gga.protocol`).

## Structure

- `gga/protocol.py` — Local `Action`, `Observation`, and key normalization helpers matching Kaggle's `gga.protocol`.
- `perception/scene.py` — Pixel-grid `Scene` perception (`signature`, `distance`, `ink_match`, `salient`, `colours`, `player`, `nearest`).
- `perception/transforms.py` — Dedicated image preprocessing (`crop`, `contrast`, `grayscale`, `quantize_colors`) and visual debug overlays.
- `actions/grammar.py` — Option grammar parser (`tap`, `hold`, `toward`, `away`, `aim`, `fire`, `click`, `wait`) and `default_options` / `start_candidates`.
- `actions/input_state.py` — Stateful `InputState` translating an `Option` + `Scene` into a GGA `Action`.
- `interface/frame_source.py` — Pluggable `FrameSource` (`BuiltInArcadeSource` for live testing, `FolderReplaySource` for recorded frames).
- `interface/pipeline.py` — Thread-safe `InterfacePipeline` connecting `FrameSource` → `perception` → `actions`.
- `interface/server.py` & `interface/static/` — Local HTTP API + web UI.

## Quick Start

```bash
python3 run_interface.py --port 8765
```

Or replay a folder of recorded game screenshots:

```bash
python3 run_interface.py --replay /path/to/frames --port 8765
```
