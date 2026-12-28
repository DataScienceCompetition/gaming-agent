# Code debt card: ported surface ahead of the model implementation

**Status:** open · **Opened:** 2026-12-27 · **Owner:** —

## What this is

An inventory of functions that are ported and tested but have no live caller yet.
Nothing here is a bug. The debt is that the v40 surface was ported verbatim
before the model that is supposed to use it exists, so "unused" is the expected
state, not a defect. Do **not** delete anything on this card until the model
implementation lands and a usage audit can be run against it.

## Why it exists

`perception/tracking/` (`CtlState`, `CtlTracker`) and `actions/steering.py` are
ported from v40 Cell 10, where the coach generated code against `CtlState`
(`s.find(...)`, `s.bfs(...)`, `s.me()`, …). In this repo the model stage is
only `HeuristicBaselineModel`, which never touches `CtlState`. The API surface
is therefore ahead of its consumer. `model/presentation.py` already writes
`s.me()` into prompt text, but no model implementation calls it.

Tests (`tests/test_ctl_perception.py`, `tests/test_perception_verbatim.py`)
are the safety net in the meantime: they pin the ported behaviour so the
surface can be wired up later without re-validating it.

## Inventory (from a static usage scan, 2026-12-27)

### No caller at all (model-facing API, not yet wired)

| Function | File | Intended consumer |
|---|---|---|
| `CtlState.find` | `perception/tracking/ctl_state.py:47` | coach code generation |
| `CtlState.moving` | `perception/tracking/ctl_state.py:56` | coach code generation |
| `CtlState.dist` | `perception/tracking/ctl_state.py:100` | coach code generation |
| `CtlState.pixel` | `perception/tracking/ctl_state.py:109` | coach code generation |
| `CtlState.row_x` | `perception/tracking/ctl_state.py:137` | coach code generation |

### Test-only (covered, not wired into the loop)

| Function | File |
|---|---|
| `CtlState.color` | `perception/tracking/ctl_state.py:72` |
| `CtlState.bfs` | `perception/tracking/ctl_state.py:169` |
| `lead`, `steer`, `dodge`, `rot_steer` | `actions/steering.py:20,38,54,103` |
| `diff_images`, `format_palette` | `model/presentation.py:17,54` |
| `ctl_still` | `perception/tracking/extractors/motion.py:20` |

### Unreferenced, intent unclear (verify before deleting)

| Function | File |
|---|---|
| `default_options`, `start_candidates` | `actions/heuristics.py:20,66` |
| `starter_options` | `actions/starter.py:17` |
| `make_point` | `gga/schemas.py:85` |
| `crop_scale_img` | `perception/frame/extractors/game_area.py:42` |

## Scan caveats

- Generic method names (`reset`, `step`, `nearest`) over-report as "used".
  This card only lists the unambiguous cases.
- `Handler.do_GET` / `Handler.do_POST` in `interface/server.py` are dispatched
  by the HTTP server framework, not by Python code — they are live, not debt.
- The coach-facing API (`CtlState.*`) is called from generated code at runtime,
  which no static scan can see. The real usage check is the model
  implementation itself, not a grep.

## Resolution procedure

1. Model implementation lands (coach → `CtlState` → actions).
2. Re-run the usage scan; anything still unreferenced *and* absent from the
   model's generated-code surface is a deletion candidate.
3. Wire up or delete, then close this card.

## Rule

No deletions from this card before step 1. If in doubt, keep it: the tests
make the surface cheap to keep and expensive to re-validate.
