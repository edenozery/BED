# CLAUDE.md

Guidance for working in this repo. Read this before making changes.

## Context: why this repo looks the way it does

BED (Basketball Event Detector) was prototyped for several months with no cleanup:
ball detection, tracking, shot classification, player/possession tracking, and
court calibration all ended up with multiple competing, copy-pasted implementations
across `bed_pipeline/`, `bed_pose_pipeline/`, `basketball_tracking_linux/`,
`training_scripts/`, `top_view_pipeline/`, `kalicalib_tools/`, and `cut_detector/`,
plus ~30 dead/crashed YOLO11 training runs and no installable package structure.

We are rebuilding it as an installable package (`src/bed/`) one subsystem at a
time, in order of maturity, porting the best/winning implementation of each
subsystem and archiving (not silently deleting) the rest. The **original prototype
directories are left in place and untouched** until a later phase explicitly ports
from them — don't delete or "clean up" `bed_pipeline/`, `training_scripts/`, etc.
without checking the phase plan below first.

## Current status (phases)

- **Phase 0 (done):** `.gitignore` rewritten to be pattern-based; ~30 dead/crashed
  YOLO11 training run directories deleted (verified via `results.csv` first — none
  ever beat the working YOLOv8n detectors); broken scripts deleted (dead
  `ball_tracking` import); ~30 historical "copy"/superseded files moved to
  `archive/` (see `archive/CLAUDE.md`).
- **Phase 1 (done):** `src/bed/common/`, `src/bed/detection/`, `src/bed/tracking/`.
  Ball detection (tiled YOLO) and three interchangeable tracking strategies, all
  verified against real sample footage. `bed detect` / `bed track` CLI commands.
- **Phase 2 (done):** `src/bed/shot_classification/`. Common `ShotClassifier`
  interface; the ResNet-LSTM backend (the one actually deployed in the original
  prototype) ported and verified end-to-end against real footage via
  `bed classify-shots`. The other four architectures the prototype tried
  (ViT-temporal, SlowFast, TimeSformer, trajectory-LSTM) are stubbed
  (`NotImplementedError`) but not implemented — that's Phase 4.
- **Phase 3 (in progress):** `src/bed/possession/`.
  - **3a (done):** `bbox_state_machine` ported from `bed_pipeline/pipeline_players.py`
    (where it was duplicated inline across two `main()` branches), plus
    `bed.tracking.interpolation` — verifying against real footage showed the state
    machine needs N *consecutive* contained frames but the detector resolves the
    ball in only ~20% of frames, so POSSESSOR was unreachable without gap-filling.
  - **3b (done):** `sam_refinement` with both backends, `samurai_backend`, `spans`.
    **SAM2/SAMURAI is verified working on MPS** (0.39 s/frame) — this contradicts
    `bed_pipeline/INSTALL_SAMURAI.md`; see `docs/samurai_setup.md` for the real
    setup, measurements, and the two quirks (sys.path import to bypass SAM2's
    `python_requires>=3.10`; unbuilt optional C++ extension).
  - **3c (done):** `pose_based` + `detection/pose.py`. Refactored, not straight-ported:
    the NONE/CANDIDATE/POSSESSOR skeleton now lives once in
    `possession/state_machine.py` and both strategies supply only their predicates,
    removing the duplication the prototype had **four** times over (twice per file
    in `pipeline_players.py` and `bed_pose_pipeline/pipeline_players.py`). Two
    deliberate deviations, documented in the module docstring: SAMURAI is no longer
    driven from inside the state machine (mask work is the separate span-refinement
    pass), and gaining vs. keeping possession keep the original's asymmetric
    predicates (wrist proximity to promote, center distance to retain).
    Verified end to end on real footage. Note the pose trigger is *stricter* than
    bbox containment, so on sparse footage it can report no possession where the
    bbox strategy does — check the resolved-ball count first, not the pose model.
- **Phase 4 (in progress):** `src/bed/training/` + `src/bed/data_prep/`.
  - **Done:** `training/common.py` (one shared loop replacing the per-script copies;
    plain PyTorch, no Lightning), and all four remaining backends ported —
    `trajectory_lstm`, `vit_temporal` (+ its legacy MIL variant so old checkpoints
    load), `slowfast`, `timesformer`. Trainers: `train_trajectory_lstm.py` and
    `train_video_clip.py` (SlowFast and TimeSformer share one, since they take
    identical input). Data prep: `hoop_features.py`, `build_hoop_features.py`,
    `rim_centric.py`. `bed train` / `bed build-dataset` CLI.
  - **Verified:** the rim-centric loader reproduces the prototype's exact
    1136/284 train/val split on the real 1420-clip dataset; a real training epoch
    runs end to end on real clips; a trained checkpoint round-trips into the
    inference backend with zero key mismatches.
  - **Not done, deliberately:** no backend has been trained to convergence. Every
    accuracy in `configs/models_registry.yaml` is still the prototype's, not
    reproduced here.
  - **A leakage hypothesis was raised here and later refuted — read the retraining
    section below before repeating it.** The claim was that the prototype's
    shot/no-shot numbers were inflated because splits were ungrouped and 82% of
    adjacent clip IDs are within 5 of each other. A controlled ablation found no
    measurable split effect. Don't re-derive the claim from the ID statistic alone.
  - The dataset builder itself is verified end to end on a 12-clip trial (raw
    clips → detection → features → training → checkpoint, via the CLI) at
    **6.75 s/clip**, so a full 3441-clip rebuild is roughly **6.5 hours**.
  - Two bugs fixed in the port, both documented in code: the prototype's
    `GroupShuffleSplit(random_state=None)` + unseeded fallback made every run's
    split different (so its reported accuracies were never comparable), and my own
    first version of `fit()` initialized `best_val_acc = 0.0`, which silently wrote
    no checkpoint at all for a run that never beat 0% accuracy.
  - Gotchas worth knowing: TimeSformer requires 224px input while SlowFast uses
    112px (its patch grid is baked into the pretrained position embeddings, and
    112px fails with an opaque reshape error) — encoded in `ARCH_INPUT_SIZE`.
    `infer_group_id` is a no-op on the rim-centric dataset (every clip infers its
    own group), so the "group-aware" split degenerates to a random one there;
    that's also what the prototype did, hence the matching split sizes.
- **Phase 5 (done):** `src/bed/calibration/`. Court-to-image homography via the
  KaliCalib keypoint network, with its own `bed calibrate` CLI. Still deliberately
  disconnected from the video pipeline — a homography is an artifact other stages
  *may* consume, not a stage they depend on.
  - **The prototype's version never worked.** `top_view_pipeline/top_view_pipeline.py`
    reimplemented the KaliCalib network from scratch and could not load the
    checkpoints it shipped with (its own loader raises "Checkpoint/model mismatch
    looks large" — the weights have `deconv1..4` and a deeper `layer3`). Now
    archived. The port imports the real definition from `third_party/KaliCalib`,
    which loads the same checkpoint with **zero** missing/unexpected keys.
  - Two traps worth remembering: the network **softmaxes internally**, so applying
    another one flattens every peak to near-uniform and makes it look like the model
    detects nothing; and a hardcoded `x[:, :, :-1]` slice in its skip connections
    constrains input size — 960x540 works, 480x270 (the nominal config size),
    480x288 and 640x352 all fail with a size mismatch.
  - Verified on real broadcast footage: 42 keypoints above 0.5 confidence forming a
    coherent perspective grid, and a fitted homography whose projected far sideline
    tracks the real court boundary closely. Inlier ratios are modest by design
    (26% @ 10px, 40% @ 20px, 71% @ 40px) because heatmaps are quarter-resolution,
    so ±8px of quantization is inherent at 1080p — hence the 20px default threshold.
  - The court model is FIBA (2800x1500cm), matching what KaliCalib was trained on.
    NBA courts are slightly larger, so expect small systematic offsets on NBA
    footage.

The full original migration-mapping table (which specific old file becomes which
new file, and every "delete outright" vs. "archive" decision) is not checked into
this repo — it lived in a Claude Code plan during the session that did Phases 0-2.
If you need it, check the transcript/plan history for that session, or re-derive it
from `archive/`'s contents and this file's phase notes, which cover the important
decisions.

## Environment

- System Python 3.9 (`/usr/bin/python3`), **no virtualenv** — packages are
  installed with `pip3 install --user`. Don't introduce a venv unless asked; match
  the existing convention.
- Install the package: `pip3 install --user -e .`
- The `bed` console script lands in `~/Library/Python/3.9/bin`, not on `PATH` by
  default. Either add it, or invoke via `python3 -m bed.cli.__main__ ...`.
- Torch resolves to MPS on this machine (Apple Silicon), not CUDA. Code that
  assumes CUDA-only behavior (a lot of the original prototype does) needs an MPS
  fallback — see `bed.common.config.resolve_device`.
- `numpy` is 2.x in this environment; don't pin `numpy<2` in `pyproject.toml` (an
  earlier attempt to match old prototype pins caused a dependency conflict with the
  already-installed torch/ultralytics stack — resolved by dropping the upper bound).

## Retraining the shot classifier: what the data actually said

The ResNet-LSTM has now been retrained here from cached embeddings over all 3440
clips. Two results, one of which corrects a claim made earlier in this file.

**1. Clip leakage: hypothesis raised, tested, and NOT supported.**

The claim was that the prototype's shot/no-shot accuracies were inflated because
its splits were ungrouped while the clip set is full of near-duplicates — 82% of
adjacent clip IDs are within 5 of each other. A controlled ablation (identical
data, identical recipe, 3 seeds, only the split changing) found no measurable
effect:

| seed | random split | grouped split | delta |
|---|---|---|---|
| 0 | 0.8808 | 0.8932 | −0.0124 |
| 1 | 0.9026 | 0.9196 | −0.0170 |
| 2 | 0.9113 | 0.8936 | +0.0178 |
| **mean** | **0.8983** | **0.9021** | **−0.0039** |

The mean difference is ~0.4 points, the sign flips across seeds, and seed variance
(~1.5 points) dwarfs it. The reasoning error was inferring *visual* near-duplication
from *ID adjacency* alone — sequential IDs appear to be consecutive distinct events,
not overlapping windows of one event. Don't re-derive the claim from that statistic.

Caveat on the refutation: this tested the ResNet-LSTM on frozen 512-D embeddings.
The trajectory-LSTM's smooth 5-D features are a different case and remain untested.
But there is now no positive evidence of leakage anywhere in this dataset.

**2. The retrained model scores ~0.90, and hyperparameter search did not improve
on it.** The prototype's own architecture reaches **0.8962 ± 0.006** (3 seeds).
That is *not* like-for-like against its shipped checkpoint's 0.8537 — this recipe
trains only the LSTM head on frozen cached ImageNet embeddings, and the prototype's
checkpoint came from a pipeline and clip set that can't be reconstructed — so read
~0.90 as "what this codebase produces", not "we beat the prototype".

A 30-trial random search (all 30 succeeded) produced a best single trial of 0.9139,
which looked like a ~1.7-point win. Re-run across 3 seeds it averaged
**0.9006 ± 0.012** against the baseline's **0.8962 ± 0.006** — a 0.4-point gap well
inside the noise. **The 0.9139 was a lucky seed, not a better configuration.**

Search marginals are worth a glance but not trust: 1-layer averaged 0.901 vs
4-layer 0.775, lower LR beat higher, smaller hidden_dim beat larger — yet the
winning config used `hidden_dim=256` and `pooling=max`, the *worst* settings by
marginal mean. Random search varies everything at once, so marginals are confounded
by bad pairings (several trials diverged, worst 0.5903).

**Implication worth acting on:** this model sits at ~0.90 regardless of split and
regardless of head hyperparameters. The LSTM head is not the bottleneck. Remaining
levers are unfreezing the ResNet (untested — caching embeddings precludes
fine-tuning, and this is the one confound against the prototype's numbers), better
ball detection feeding the crops, or more data.

**Method note for future work here:** both times a promising effect showed up in a
single run (leakage, then the HPO win), a 3-seed re-run erased it. Seed noise on
this dataset is ~1.5 points. Don't report a difference smaller than that without
multiple seeds.

Tooling notes:

- `group_by_id_proximity` is kept as the default split despite the null result: it
  costs nothing, and it's the more conservative choice for datasets or models where
  duplication *would* matter. `infer_group_id` is a no-op on these filenames (3369
  groups from 3441 clips), which is why it exists at all.
- `bed build-dataset shot-embeddings` caches ball-crop ResNet features once
  (~6.4 h measured, resumable — cached clips are skipped), so training touches no
  video and runs no CNN. That's what makes a trial take ~1 minute and search
  practical. Uses stock ImageNet weights rather than the deployed checkpoint's
  ResNet, so a fresh run isn't seeded from the model it's being compared against.
  The backbone is frozen, so this cannot reproduce the prototype's
  freeze-then-unfreeze schedule — a deliberate trade for cheap search, and a real
  confound when comparing against its numbers.
- `bed tune` runs random search over 8 hyperparameters.

## Ball tracking: measured for the first time

`data/ground_truth/finals2025.jsonl` holds 330 hand-labeled frames of
`videos/finals2025.mp4` (307 visible, 23 genuinely absent), across four segments
chosen by `scripts/find_hard_segments.py` for occlusion, ambiguity and scene cuts.
It is **tracked in git** — irreplaceable human effort. Evaluate with
`scripts/eval_ball_tracking.py`.

**Read the numbers on the informative subset, not the full 330.** 209 of the 330
labels are the detector's own output ratified by a keypress, so "raw detections"
scores those correct by construction. The remaining 121 frames (98 visible) carry
independent information: 41 where the detector was confidently *wrong*, 57 where it
found nothing but the ball was visible, 23 genuinely absent.

On the informative subset, and pooled over all 330 frames with gap-filling enabled
(`--max-gap 25`, which matters -- at 15 the longest detector gap is excluded and
SAMURAI's advantage disappears):

| strategy | accuracy | FP on absent frames | p90 err |
|---|---|---|---|
| **raw + SAMURAI-fill** | **0.951** | 1.000 | **12.6** |
| bytetrack + SAMURAI-fill | 0.948 | 1.000 | 14.5 |
| raw + interp-fill | 0.919 | 1.000 | 15.6 |
| bytetrack + interp-fill | 0.915 | 1.000 | 16.1 |
| offline_dp + SAMURAI-fill | 0.896 | 1.000 | 23.7 |
| raw detections (no fill) | 0.805 | 0.000 | 5.4 |
| bytetrack alone | 0.779 | 0.000 | 5.4 |
| windowed_dp | 0.326 | 0.000 | 4.3 |

**The best configuration is the simplest: raw highest-confidence detection plus
SAMURAI gap-bridging, with no frame-to-frame association at all.** All three
tracking strategies score *below* raw detections on their own, and putting
bytetrack ahead of SAMURAI makes both accuracy and p90 worse. The association layer
-- roughly 600 lines including a ResNet-embedding similarity graph and two Viterbi
implementations -- is beaten by `max(candidates, key=conf)`.

**False positives are 1.000 for every filler.** All of them invent a ball in all 23
genuinely-absent frames. Gap-filling improves *where* the ball is placed, never
*whether* one should be. Nothing tested addresses this: not interpolation, not
SAMURAI, not mask-size thresholding, not gap-length capping (real gaps are
19/6/4/4/4/3/3 frames, absent runs 9/2/3/9 -- they overlap). This is the dominant
remaining defect in ball tracking. `scripts/render_tracking_video.py` shows it
directly: on a red-tinted (ball-absent) frame you can watch a magenta box track
something on the sideline with full confidence.

Caveat on the SAMURAI margin: most of its advantage over interpolation comes from a
single 19-frame gap. Deterministic rather than seed-noise, but a sample of one gap
on one clip -- worth confirming on a second labeled clip before treating 0.951 as
settled.

Median localization error is ~0px across the board and should be ignored — it is an
artifact of most labels being accepted detector output.

## Better ball tracking did NOT improve shot classification

Worth knowing before investing further in tracking for the sake of the shot model.

Ball tracking was taken from 0.805 to 0.951 accuracy on hand-labeled frames (raw
detections -> raw + SAMURAI gap-bridging). The full 3441-clip dataset was then
rebuilt through detect -> track -> embed so the classifier would see crops centred
on tracked ball positions instead of frame centres. Retraining ResNet-LSTM on old
vs new embeddings, identical config, 3 seeds each:

    old embeddings (raw detections, no gap-fill)   0.8981 +/- 0.008
    new embeddings (raw + SAMURAI tracking)        0.8942 +/- 0.002

No improvement -- 0.4 points worse, inside the noise.

**The likely reason is the crop size.** `crop_ball_context` uses
`side = min(h, w) // 2`, i.e. a 360x360 region of a 1280x720 clip: 14% of the frame,
in which a ~32px ball occupies 0.8%. Shifting that window by a few dozen pixels
barely changes what the ResNet sees, so ball position is nearly irrelevant to it.
That crop was inherited from the prototype and preserved deliberately to stay
compatible with its checkpoint -- but a model trained here is not bound by it.

The untested follow-up: a much tighter crop would make ball position matter, and
might only work *with* accurate tracking. Re-running `embed` with a smaller crop
plus a retrain is ~30 minutes, since detection and tracking are already cached.

Tracking accuracy is still worth having for **possession**, where the ball's
position relative to a player's box is the entire signal and a 30px error is the
difference between two players.

## Shot classification: what actually moved the number

Three architectures on identical 560px ball-centered crops, identical clip-ID
grouped split, same seeds. Compare **paired per seed** -- split variance (sd ~0.010)
is larger than most real effects here (~0.003 variance), and an unpaired view hid a
genuine 1.5-point result earlier.

| model | mean | backbone |
|---|---|---|
| **SlowFast** | **0.9265** | end-to-end |
| ViT-temporal, tuned | 0.9126 | frozen |
| ViT-temporal, baseline | 0.9047 | frozen |
| ResNet-LSTM | 0.8917 | frozen |

Paired: SlowFast > ViT by +0.020 (3/3 seeds, t=3.5); ViT > ResNet-LSTM by +0.015
(3/3, t=8.7).

**SlowFast's win is architectural, not capacity.** The obvious objection was that it
trains end-to-end while the others use frozen backbones. Tested directly: fine-tuning
the ViT's last 4 blocks (1.78M params, 2-epoch head warmup, backbone LR/10) moved it
+0.0015 -- nothing. Giving ViT trainable parameters did not close the gap, so what
SlowFast has is 3D convolution over time, not more weights.

**Nothing else helped, across 32 trials.** A 16-configuration search run on two
backbones found no significant effect from augmentation (temporal crop, frame
dropout, feature noise, mixup), label smoothing, weight decay, dropout, layer count,
head count, learning rate or batch size. A 4x larger frozen backbone (vit_small,
22M vs vit_tiny 5.7M) gave +0.003 (t=1.3, noise). The two backbones' leaderboards
even *disagreed* on which config was best, which is the signature of ranking noise --
reading the leaderboard alone would have produced a confident wrong answer.

**The one real gain came from an interaction.** Label smoothing 0.1 alone: +0.002.
lr 1e-4 alone: +0.004. Together: **+0.0079, 5/5 seeds** (0.9047 -> 0.9126). A
one-factor-at-a-time sweep structurally cannot find that, which is exactly why the
16-trial search concluded "nothing works".

**Ensembling does not help either.** Averaging ViT and SlowFast probabilities gives
0.9250 against SlowFast's 0.9265 -- worse, on 1/3 seeds. They agree on ~94% of clips,
so there is too little diversity to exploit, and on the 6% where they differ the
weaker model drags the average down.

**Production model: SlowFast, 0.9265** (`configs/models_registry.yaml` ->
shot_classification.slowfast.v2_shot). Requires `PYTORCH_ENABLE_MPS_FALLBACK=1` on
Apple Silicon: `aten::max_pool3d_with_indices` has no MPS kernel, so it runs on CPU
at ~11 min/epoch.

**The overfitting diagnosis was wrong.** Every model reaches train ~1.000 at val
~0.92, and the natural inference -- memorisation, so regularise -- does not hold:
augmentation and every other regulariser did nothing. The frozen features simply do
not contain more extractable signal, so constraining the head cannot surface any.
Overfitting was a symptom, not the bottleneck.

## Conventions established so far

- **Pluggable-backend interfaces** wherever the original prototype had multiple
  competing implementations with no clear winner: `bed.tracking.base.BallTracker`
  (3 strategies), `bed.shot_classification.base.ShotClassifier` (5 architectures,
  1 ported). `bed.possession.base.PossessionTracker` will follow the same pattern
  in Phase 3. Selection happens through a `factory.select_strategy()` /
  `registry.get()` function per module — the orchestrator never imports a concrete
  backend directly.
- **`configs/models_registry.yaml` is the single source of truth** for which
  checkpoint is "the" one for each subsystem, replacing the original prototype's
  tribal knowledge scattered across dozens of `args.yaml`/`results.csv` files.
  Every new ported model gets an entry here (`status: production` /
  `candidate` / `overfit_flagged` / `experimental`, plus documented metrics) even
  before the model itself is physically moved into `models/`.
- **Don't perpetuate dead config flags.** The original prototype had a `--context`
  crop-size flag that was silently ignored everywhere it appeared. Rather than
  wiring it up to do something new (which would change the crop distribution a
  pretrained checkpoint was trained on, silently degrading it), `bed.data_prep.
  embeddings.crop_ball_context` just doesn't expose that parameter — it documents
  in its docstring exactly why. `bed.common.geometry.crop_square`, used for
  contexts where there's no pretrained-checkpoint constraint, has a fully
  functional `context` parameter.
- **Faithful porting, with bugs fixed and called out explicitly.** When porting
  ported code from the original prototype, preserve its exact numerical behavior
  by default (many trained checkpoints depend on exact crop/preprocessing
  distributions). If you find an actual bug while reading the original source
  (two have been found and fixed so far — see git log for
  `bd72601`: a strict `state_dict` load that crashed on the prototype's own default
  checkpoint, and a classification path that ignored the model's configured
  pooling mode), fix it in the port, verify the fix doesn't change output for the
  currently-deployed checkpoint, and document the bug and the fix in the commit
  message and a code comment. Don't silently "improve" things beyond that.
- **New detection/tracking data uses JSONL** (`bed.common.detections.write_jsonl` /
  `read_jsonl`), not the legacy `frame:class,x1,y1,x2,y2,conf;...` text-log format.
  A compatibility reader (`read_legacy_text_log`, and the format-sniffing
  `load_detections`) still parses the old format so existing cached `.txt`
  detection files from the original prototype keep working as inputs.
- **Large binaries never go in git.** `.gitignore` is pattern-based (`*.pt`,
  `*.pth`, `*.mp4`, etc.) plus explicit directory ignores for `data/`, `models/`,
  `outputs/`, `SAMURAI/`, `third_party/`, and every cache/model-run directory in
  the original prototype. If you add a new directory that will hold trained
  weights or generated video, add it to `.gitignore` in the same change.

## Testing

```bash
python3 -m pytest tests/unit -v
```

Prefer true unit tests on synthetic fixtures (see `tests/unit/test_tracking.py` for
the pattern: construct detections by hand, assert specific rejection/interpolation
behavior). `tests/unit/test_registry.py` is the one exception that touches real
files on disk (checks that registry-referenced weight paths exist) — keep that
kind of check minimal and fast, not a full model-loading integration test, unless
you're specifically verifying a newly-ported backend end-to-end (which is worth
doing manually against real sample footage before committing, even if it doesn't
become a permanent automated test — see how Phase 1/2 backends were verified
against `bed_pipeline/43_cropped_annotated.mp4` during porting).

## Mistakes made so far (don't repeat)

- When batch-moving files with `mv` into a shared destination directory, **check
  for filename collisions across sources first**. During the Phase 0 archive move,
  two different files named `pipeline_slowfast.py` (from `bed_pipeline/` and
  `bed_pose_pipeline/`) were moved into the same `archive/pipeline_slowfast_monolith/`
  directory in separate `mv` commands — the second silently overwrote the first,
  and the `bed_pipeline/` version was unrecoverable (never tracked in git, no local
  Time Machine snapshots). Low-cost fix: `ls` the destination for name collisions
  before moving, or move to distinctly-named destinations and rename after.
- Before deleting anything that looks like a "dead" training run or duplicate file,
  verify it first (check `results.csv`/`diff -q` against the file you think it
  duplicates) rather than trusting a prior research pass's classification alone —
  the exploration reports that informed this reorg were thorough but not
  infallible, and re-verification during Phase 0 did catch things worth
  double-checking.
