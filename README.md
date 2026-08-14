# BED — Basketball Event Detector

Finds shots in basketball video and says whether they went in.

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python3 -m bed.cli.__main__ analyze \
    --video videos/finals2025.mp4 --output outputs/analysis.json

python3 -m bed.cli.__main__ render \
    --analysis outputs/analysis.json --output outputs/shots.mp4
```

`analyze` runs the whole pipeline — ball detection → ball tracking → rim detection →
scene cuts → shot release detection and timing → made/missed and timing — and writes one
JSON with every shot's release frame, resolution frame, call, and confidences. `render`
turns that into an annotated video. Both work on a full game; analysis costs about
6 minutes of compute per minute of video, rendering about 30 seconds.

**Read `CLAUDE.md` before changing anything.** It carries the measurements behind every
default, and several results that contradict the obvious guess.

## Install

System Python 3.9, no virtualenv (packages via `pip3 install --user`):

```bash
pip3 install --user -e .
```

`torch`, `ultralytics`, `opencv-python`, `numpy` and `pyyaml` are expected to be present
already. The `bed` console script installs to `~/Library/Python/3.9/bin`, which is
probably not on your `PATH` — either add it, or invoke the CLI as a module:

```bash
python3 -m bed.cli.__main__ --help
```

On Apple Silicon, anything involving SlowFast needs `PYTORCH_ENABLE_MPS_FALLBACK=1`:
`aten::max_pool3d_with_indices` has no MPS kernel and must fall back to CPU.

## Commands

| command | what it does |
|---|---|
| `analyze` | the whole pipeline, video in → shots out |
| `render` | annotated video from an `analyze` result |
| `detect` / `track` | ball detection and trajectory resolution on their own |
| `classify-shots` | shot/no-shot over sliding windows |
| `track-possession` | who has the ball (not yet part of `analyze`) |
| `calibrate` | court homography (standalone artifact) |
| `train` / `build-dataset` / `tune` / `prepare-clips` | training and data prep |

Run `bed <command> --help` for flags.

## Which models are "the" models

`configs/models_registry.yaml` is the single source of truth: which checkpoint is current
for each subsystem, its measured metrics, and its status (`production` / `candidate` /
`superseded` / `overfit_flagged` / `experimental`). Exactly one entry per task is
`production`. Query it from Python with
`bed.common.registry.ModelRegistry().get(category, name)`.

## Layout

```
src/bed/                 the package (~10,400 lines)
  common/                detections, video I/O, scene cuts, registry, device resolution
  detection/             YOLO detectors: ball, player, rim, pose
  tracking/              ball trajectory: 3 strategies behind one interface + gap filling
  pipeline/              the orchestrator: cached stages, events, rendering
  shot_classification/   shot/no-shot, release timing, made/missed, attribution
  possession/            who has the ball — built, not yet wired into the pipeline
  calibration/           KaliCalib court keypoints -> homography
  data_prep/ training/   dataset builders and trainers
  evaluation/            ROC-AUC, paired deltas, bootstrap CI
  cli/                   the `bed` entrypoint

configs/                 models_registry.yaml and pipeline configs
scripts/                 evaluation harnesses and dataset builders (import from src/bed/)
tests/unit/              284 tests, synthetic fixtures, ~2 s
data/ground_truth/       hand labels — tracked in git, irreplaceable
docs/                    SAM/SAMURAI setup
```

`datasets/`, `videos/`, `outputs/` and most of `data/processed/` are **symlinks** into the
original prototype repository so ~140 GB is shared rather than duplicated. If that repo
moves, re-point the symlinks; nothing else depends on where it is.

## Testing

```bash
python3 -m pytest tests/unit -v
```

True unit tests on synthetic fixtures — no weights or video needed — except
`tests/unit/test_registry.py`, which checks that every path in the registry exists.

For anything touching a model, also run `bed analyze` on `videos/finals2025.mp4` before
committing: it should return 7 releases and 6 made / 1 missed.

## Status

Ball detection, tracking, rim detection, scene cuts, shot release detection and timing,
made/missed, and court calibration are all built and measured. **Possession is the next
subsystem** — the components exist and are verified in isolation, but nothing is wired
into `analyze` and there is no possession ground truth yet.

The largest open caveat: nothing is validated on *continuous* footage. Every accuracy
comes from pre-cut clips or hand-labelled frames, and a full-game run produced a 64%
field-goal rate against a realistic ~46–50%. `CLAUDE.md` has the details and the shortest
path to settling it.
