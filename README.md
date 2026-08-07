# BED — Basketball Event Detector

BED detects basketball events (shots, and eventually possession/who-has-the-ball)
from broadcast video. It's mid-reorganization: this repo started as a long-running,
unstructured research prototype (many competing implementations of the same idea,
tried and mostly abandoned), and is being rebuilt piece by piece into the installable
`bed` package under `src/bed/`, one subsystem at a time, in order of maturity.

**Current status:** all five subsystems are ported — ball detection + tracking,
shot classification (all five backends), player/possession tracking (bbox, pose,
and SAM/SAMURAI mask refinement), training + data prep, and court calibration.

What's *not* done: no model has been trained to convergence here, so every accuracy
in `configs/models_registry.yaml` is still the original prototype's rather than
reproduced — and several of those numbers are flagged as untrustworthy. See
`CLAUDE.md` for the reorg reasoning, conventions, and the per-phase caveats.

## Install

No virtualenv is currently used in this project (system Python 3.9, packages
installed with `pip3 install --user`). To install:

```bash
pip3 install --user -e .
```

This pulls in `pydantic`, `typer`, `scipy`, `scikit-image`, `tqdm` if missing;
`torch`/`ultralytics`/`opencv-python`/`numpy`/`pyyaml` are expected to already be
present (they're shared with the rest of the legacy prototype code in this repo).

The `bed` console script installs to `~/Library/Python/3.9/bin`, which is likely not
on your `PATH`. Either add it:

```bash
export PATH="$PATH:$HOME/Library/Python/3.9/bin"
```

or invoke the CLI as a module without needing `PATH` changes:

```bash
python3 -m bed.cli.__main__ --help
```

## Usage

```bash
# Detect the ball in every frame, write candidate detections (JSONL)
bed detect --video path/to/game.mp4 --output detections.jsonl

# Resolve a single ball trajectory per frame from those candidates
bed track --detections detections.jsonl --output tracked.jsonl --strategy windowed_dp

# Full pipeline: detect -> track -> classify sliding windows as shot / no-shot
bed classify-shots --video path/to/game.mp4 --output shots.json

# Who has the ball: detect ball+players -> track -> fill gaps -> possession spans
bed track-possession --video path/to/game.mp4 --output possession.json

# ...optionally refining possessor boxes with segmentation masks
bed track-possession --video path/to/game.mp4 --output possession.json \
    --refine sam2_samurai
```

`--strategy` for `bed track` is one of `bytetrack` (cheap/online, no lookahead),
`offline_dp` (full-video Viterbi smoothing, resets at scene cuts), or `windowed_dp`
(embedding-similarity based; this is what `classify-shots` uses internally, and what
the original prototype's production pipeline used).

`--refine` for `bed track-possession` tightens each possessor box using segmentation
masks: `sam2_samurai` (recommended — ~0.39 s/frame, temporally coherent) or `sam1`
(~2.86 s/frame, per-frame). Both need extra dependencies and are optional; see
`docs/samurai_setup.md`.

Court calibration is standalone — it produces a homography artifact rather than
feeding the video pipeline:

```bash
bed calibrate --video game.mp4 --output homography.txt --overlay check.jpg
```

Run `bed <command> --help` for the full flag list on any command.

## Training

```bash
# Build the trajectory-LSTM's feature dataset from raw clips. This runs ball and rim
# detection over every clip -- measured at ~6.75 s/clip, so the full ~3400-clip
# shot/no_shot set is roughly a 6.5-hour job. Use --limit for a trial run first.
bed build-dataset hoop-features \
    --clips-root datasets/shot_vs_noshot_clips \
    --output data/processed/hoop_features.npz --limit 20

# Train a backend; checkpoints land in the format bed.shot_classification loads
bed train trajectory-lstm --data data/processed/hoop_features.npz --output-dir runs/traj1
bed train slowfast    --data datasets/shot_vs_noshot_clips/shot_made_missed_small_rim_centric_small --output-dir runs/sf1
bed train timesformer --data datasets/shot_vs_noshot_clips/shot_made_missed_small_rim_centric_small --output-dir runs/tsf1
```

Each run writes `best_model.pt` and `history.json` (rewritten every epoch, so an
interrupted run still leaves usable metrics). Point a `configs/models_registry.yaml`
entry at the checkpoint to make it loadable by name.

### Retraining and tuning the shot/no-shot classifier

```bash
# One-time: cache ball-crop ResNet embeddings for every clip.
# ~6.2 s/clip (~6.5h for the full 3441-clip set) and resumable -- re-running skips
# whatever is already cached, so an interrupted run just picks up where it stopped.
bed build-dataset shot-embeddings \
    --clips-root datasets/shot_vs_noshot_clips \
    --output data/processed/shot_embeddings

# Then training is seconds per run, which makes random search practical
bed tune --cache-dir data/processed/shot_embeddings \
         --output-dir outputs/hpo --trials 30
```

The split is grouped by clip-ID proximity. This was originally added on the theory
that the dataset's many near-adjacent clip IDs meant overlapping windows of the same
play, which a random split would leak across train and val. **A controlled ablation
found no measurable effect** (mean difference 0.4 points across 3 seeds, sign
flipping, well inside seed noise) — see `CLAUDE.md` for the numbers. Grouping is
kept as the default because it costs nothing and is the safer choice, not because
it demonstrably helps here.

The retrained ResNet-LSTM reaches **~0.90** val accuracy on this data. Note this is
not directly comparable to the prototype's 0.8537: training here uses a frozen
ImageNet backbone over cached embeddings, while the prototype's checkpoint came from
a pipeline that can't be fully reconstructed.

## Which models are "the" models

`configs/models_registry.yaml` is the single source of truth for which trained
checkpoint is current/production for each subsystem, along with its documented
metrics and status (`production` / `candidate` / `overfit_flagged` / `experimental`
/ etc.). Don't guess from filenames in `basketball_detector/` or
`shot_detection_models/` — check the registry, or call
`bed.common.registry.ModelRegistry().get(category, name)` from Python.

## Project layout

```
src/bed/               the new, actively-developed package
  common/               config, model registry, Detection/Track dataclasses, video I/O, geometry
  detection/             YOLO-based detectors (ball, player, rim, pose)
  tracking/              3 ball-tracking strategies behind one interface, + scene-cut detector
  shot_classification/   ShotClassifier interface + all 5 backends
  possession/            bbox state machine, pose-based, SAM/SAMURAI refinement
  calibration/           KaliCalib court keypoints -> homography (standalone)
  data_prep/             hoop features, rim-centric clips, embeddings
  training/              shared loop + per-backend trainers
  pipeline/              empty -- end-to-end orchestrator, built once enough stages exist
  cli/                   `bed` command-line entrypoint

configs/                 models_registry.yaml (see above), default.yaml, per-pipeline configs
tests/unit/               pytest suite for src/bed/ (130 tests, all passing)
archive/                  historical prototype snapshots kept for reference only -- see archive/CLAUDE.md

bed_pipeline/, bed_pose_pipeline/, basketball_tracking_linux/, top_view_pipeline/,
training_scripts/, kalicalib_tools/, cut_detector/
                          the ORIGINAL prototype code, left in place as the reference
                          implementation. Everything worth carrying forward has now
                          been ported into src/bed/; these are no longer the code to
                          run, but are kept for provenance and comparison.
```

## Testing

```bash
python3 -m pytest tests/unit -v
```

All 130 tests are true unit tests on synthetic fixtures (no trained weights or
video required) except `tests/unit/test_registry.py`, which checks that the weight
paths referenced by `configs/models_registry.yaml` actually exist on disk.

## Reorg plan

The full phased plan (directory structure, migration mapping of every legacy file,
phase-by-phase rationale) is not checked into this repo -- it lives in this
project's Claude Code plan history. `CLAUDE.md` has a self-contained summary of
where things stand and what's next, so a fresh session doesn't need the original
plan file to keep going.
