# Architecture decisions: perception

Status: living record. Decisions made while splitting the original mixed
perception into `perception/frame/` and `perception/tracking/`.

## Why perception is split into `frame` and `tracking`

Before the split, frame handling and temporal tracking were mixed in one
module. They are now two subpackages, because they run at **different stages
of the workflow** and do different kinds of work:

```
interface -> Pipeline (frame) -> TrackingPipeline -> model -> actions
```

### `frame/` — first, by default, on every step

Runs first, immediately when a request comes back from the game (GGA), before
anything else in the loop. It is deliberately a **lazy blob finder**: it
transforms the raw screenshot, locates the game area, computes `ctl_view`
and a fingerprint, and gives an approximate player position — then offloads
the heavy work to `tracking/`. It is the cheap, per-frame pass.

### `tracking/` — deeper, temporal, second

Built for the in-depth work: multi-step blob tracking, motion, scene
shift, and the `CtlState` query API. It runs after `frame/`, consuming the
`ProcessedFrame` the frame pipeline produced, and is the surface the model
side consumes (in the notebook, `CtlState` was handed to the coach-generated
`control(s)` function).

### Independence

Neither subpackage imports the other. The two are coupled only through the
shared data contracts in `gga/schemas.py` (`ProcessedFrame`,
`TrackedFrame`) and through `loop.py`, which runs the frame pipeline first
and passes its result into the tracking pipeline. The split was safe because
there was no code depending on the other side.

### Extensibility

The split anticipates more perception flows. The model may need to watch
multiple frames at once — a secondary pipeline while the model is running,
or a feeding process for RNNs. New flows get their own subpackage under
`perception/` rather than growing `frame/` or `tracking/`. If flows end up
sharing logic, a dedicated shared module inside `perception/` will hold it
to avoid boilerplate. For now nothing is shared; the layout is as-is.

## Package anatomy

Each subpackage has the same shape. `loop.py` talks only to the pipelines;
everything else is internal.

### `pipeline.py` — the endpoint

The touch point for the rest of the system. `loop.py` interacts with the
package through the pipeline alone, and the pipeline feeds the other
packages whatever dependency/result the flow needs — no complex nets reaching
all over the package. A flow that doesn't need to be written anywhere else
can live in the pipeline itself.

### Representative class — the model-facing surface

Each subpackage has a representative class that may be handed to the model:
`Scene` in `frame/`, `CtlState` in `tracking/`. These are the objects the
model side queries, rather than raw frames or internal state.

### `config.py` — unified configuration

No hard-coded, hard-to-find shared configuration scattered through modules.
Everything tunable lives in `config.py` — even if only one module uses it.
Each parameter must be accompanied by a comment describing what it is.

### `schemas.py` — schemas per feature

The file for the subpackage's data schemas. Schemas are unique per feature,
so other packages access them through this file rather than reaching into
internals.

### `extractors/` — hide the math

A refactor of the colour/blob/frame math into small extractor modules. The
point is readability: the pipeline reads as a flow of intent, and the
colour/blob/frame junk is hidden behind the extractor functions.

## Notes

- `frame/` also has `transforms.py` (raw JPEG preprocessing) and
  `scene.py` (the `Scene` class); `tracking/` also has `tracker.py`
  (`CtlTracker`) and `ctl_state.py` (`CtlState`). The five elements above are
  the common shape, not an exhaustive file list.
- This file records decisions and rationale, not code specifics — those are
  in the code. Corrections to this record are welcome when the notebook or
  the code disagrees.
