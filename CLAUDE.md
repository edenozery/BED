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
- **Phase 3 (components done, NOT integrated):** `src/bed/possession/`. All three
  sub-phases below are ported and verified in isolation, but **no possession strategy is
  wired into `bed analyze`** — the pipeline caches player boxes and never uses them.
  **This is the next subsystem to work on; see "Possession: the next subsystem" below
  before starting, especially the note that its original blocker has since disappeared.**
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
- **Phase 6 (in progress, on branch `shot-outcome-and-timing`):** event detection on
  *continuous* footage rather than pre-cut clips — made/missed, shot timing, and shot
  release. This is where all the recent work went and where the open problems are. Each
  has its own detailed section below; the short version:
  - **Made/missed: done.** Rim-centered SlowFast, test AUC 0.9350 +/- 0.0086 (5 seeds).
  - **Release detection + timing: done and measured against human labels.** The model
    finds 25/25 random releases; timing accuracy depends entirely on the placement rule.
  - **End to end works** on real footage: `scripts/shot_outcomes.py` runs release
    detection then made/missed over a whole video. The old blocker (the 5 s shot
    classifier flagged ~93% of frames on continuous footage) is bypassed -- the 1.5 s
    release model, not the shot classifier, is what detects shots now.
  - **What is missing is validation, not capability**: there are no made/missed labels on
    continuous footage, so the outcome calls are unscored outside the pre-cut clip set.

**Where to pick up.** The owner's chosen next focus is **possession — detecting and
tracking the player who has the ball**; read "Possession: the next subsystem" below. After
that, in rough order of value:
1. **Label the shot calls on real footage** — `outputs/analysis_game7_full.json` has 33
   shots and `outputs/game7_shots.mp4` renders them. Nothing about continuous-footage
   detection or made/missed is validated, and the 64% field-goal rate against a realistic
   ~46-50% says something is wrong in one of two directions that labels would separate.
2. **Ball-tracking false positives**: every gap-filler invents a ball in all 23
   genuinely-absent frames (FP rate 1.000). Nothing tested touches this, and it matters
   much more for possession than it did for shots.
3. **A second labelled clip** for ball tracking — SAMURAI's margin rests on one 19-frame
   gap on one clip.
4. **Release-timing labels on non-training clips** — 8 of the 25 random clips were in the
   release model's training set.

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

## Shot *timing*: the window classifier is the wrong tool, and that is structural

`bed.shot_classification.localize` + `scripts/locate_shots.py` time each shot to the
release frame. The route there corrected three of my own wrong assumptions, all worth
not repeating.

**A sliding window cannot localise a release, at any stride.** Slide a 5 s window over
one shot and every window containing it scores high, so the response is a *plateau as
wide as the window*, not a peak. Its argmax is +/- 2.5 s. A finer stride sharpens the
plateau's edges and adds no timing information. `test_locate_shots_beats_the_plateau_argmax`
pins this: on a synthetic plateau the argmax is >30 frames off, the fused localiser
within 5.

**What actually times a shot is the ball, and the decisive test is the rim.** The final
design is rim-arrival-first: find where the ball reaches the hoop, then walk *backwards*
to the start of that flight. Four filters, each one added because the previous version
demonstrably failed on `videos/finals2025.mp4`:

| filter | why | effect |
|---|---|---|
| duration >= 12 frames, rise >= 150 px | every dribble bounce is a rising run | 59/min -> 12/min |
| no run crosses a scene cut | at a cut the ball "moves" hundreds of px | removed ~6 fabrications |
| ball must reach within 150 px of the rim | a pass or dribble never does | 13 launches -> 6 |
| backtrack from the arrival, not forward from the first ascent | on a drive the first rise is the dribble | fixed a ~2 s error |

Ascent runs are bimodal (median rise 79 px, p90 399 px) and rim distance is starkly so:
6 launches within 50 px, 7 no closer than 288 px, nothing between. Both thresholds sit
in empty valleys, not on a tuned edge.

Result on finals2025.mp4: **7 shots in 67 s**, 5 with reliable timing, 2 flagged
`timing_reliable: false` because the broadcast cut to a camera already showing the ball
in flight — the shot is real, the release happened off-camera.

**Three mistakes I made reading this data, all of the same kind: judging from too small
a view.**

1. Called a genuine long three "a player dribbling" from a +/-15-frame ball-centred
   contact sheet. Ball-centred crops *clip at the image edge*, silently re-centring the
   panel. The trajectory data was unambiguous — 74/80 frames detected at conf ~0.85
   tracing a clean parabola. `scripts/inspect_releases.py --full-frame` exists because of
   this; prefer it for verification.
2. Emitted one event per positive classifier region. Fine for a sharp gate, but the gate
   saturates on continuous footage, making the whole video one region and collapsing
   every shot into one event. Events are now keyed to ball launches, not regions.
3. Assumed rim proximity fixed the timing too. It only confirms a shot *occurred*.

**The classifier contributes almost nothing here.** It fires on 593/933 windows (64%),
so as a gate it barely filters; essentially all the precision comes from ball kinematics
plus the rim. That is the same domain-shift failure noted below — worth remembering
before optimising the classifier further *for this purpose*.

**Not validated numerically.** There is no labelled release-frame ground truth in the
repo, so none of this is scored — it was checked by eye on 7 events. Before trusting the
timing, label release frames on a clip the way `data/ground_truth/finals2025.jsonl` was
built. The seven-events-in-67 s figure is plausible, not verified.

## Made-vs-missed: the prototype's dataset is confounded (verified)

Before using any made/missed number from this repo, know this.

`datasets/shot_vs_noshot_clips/shot_made_missed_small_rim_centric_small` (1420 clips, the
set **every** prior made/missed checkpoint trained on) is not a random balance of the
2002-clip pool. It is a **prefix cut of the clip-ID axis**: every kept `missed` clip has
ID <= 3751, every one of the 582 discarded ones has ID >= 3763, and `made` spans 15-6856.

| set | ID-threshold oracle | majority |
|---|---|---|
| balanced 1420 | **0.7275** | 0.5183 |
| full 2002 | 0.6339 | 0.6324 |

So 348 made clips (24.5% of that set) sit where **zero** missed clips exist, and knowing
only `id > 3751` scores 0.7275. The shortcut is learnable from pixels: nearest-centroid on
cached mean-pooled ViT features predicts the ID region at **0.724** within made clips and
**0.698** within missed (majority ~0.53) — content drift across source games.

Those same mean-pooled features carry **no** made/missed signal (0.548 vs 0.632 majority;
0.501 in the confound-free zone), which is expected — the outcome is a ~0.5 s event and
mean-pooling destroys it.

**Therefore `slowfast v1_64f`'s 0.9225 is retired, not beaten.** It is also the max of a
7-epoch oscillating history (`0.891, 0.908, 0.905, 0.877, 0.9225, 0.873, 0.866`, sd 0.019)
at n_val=284 where one SE is 1.8 points, and its three sibling runs differ in frames *and*
optimizer *and* augmentation at once. **Train on the full 2002-clip pool** (736 made /
1266 missed, 36.8/63.2), which is clean.

## Made-vs-missed: results (rim-centered SlowFast wins)

**Production model: `shot_outcome.slowfast_rim.v1`, test ROC-AUC 0.9350 +/- 0.0086
(5 seeds).** All numbers below are on a frozen 316-clip test set drawn *before* any
training from the clean 2002-clip pool, epoch selected on validation AUC. AUC is primary
because the pool is 63/37, where always-"missed" scores 0.632 accuracy.

| model | input | test AUC |
|---|---|---|
| **SlowFast** | **rim-centered, whole clip** | **0.9350 +/- 0.0086** |
| SlowFast | ball-centered, whole clip | 0.9128 +/- 0.0091 |
| SlowFast | ball-centered, tail | 0.9022 |
| SlowFast | rim-centered, tail | 0.9065 |
| ViT frozen | ball-centered, tail | 0.8399 |
| ViT frozen | rim-centered, tail (vit_small) | 0.7511 |
| ViT frozen | rim-centered, whole clip | 0.6467 |
| ViT frozen | rim-centered, +/-0.5 s on arrival | 0.5815 |

Rim beats ball by **+0.0221 (t=3.6, 4/5 seeds)**.

**The frozen tier is actively misleading on this task, and nearly caused the wrong call.**
With frozen ViT features rim sits 16 points *behind* ball (0.647 vs 0.805) and the obvious
reading is "rim-centering is wrong". It is an artifact of the backbone: a ~14 px ball is
0.4% of a rim crop and does not survive global average pooling, whereas a ball-centered
crop keeps the ball at the centre of every frame so even a global vector encodes it.
End-to-end training gains rim **+0.18** and reverses the ranking. Corroborating evidence
for the pixel-size mechanism: rim accuracy falls monotonically as the crop widens and the
ball shrinks (320 px 0.647 -> 560 px 0.611), while 4x more frozen capacity (vit_small)
buys only +0.01.

**Do not cheap-tier a small-object task.** The frozen-feature tier is fast and was right
about the sibling shot/no-shot task, but here it inverted the answer.

**Whole clip beats an arrival-aligned tail end-to-end (+0.026, t=8.3, 3/3)** -- the exact
opposite of the frozen tier, where the tail won by +0.10. SlowFast learns what to attend
to temporally, so extra context helps; a frozen head cannot ignore the pre-arrival footage
and gets diluted by it. A large amount of window-engineering (offset sweeps, tail-start
sweeps) was solving a problem that only exists downstream of a frozen backbone.

**Nulls:** horizontal-flip augmentation -0.0023 (2/3) despite made/missed being genuinely
flip-invariant; vit_small over vit_tiny +0.01; wider rim crops hurt.

**Method note:** an intermediate 3-seed comparison read +0.0197 at t=1.9, 2/3 -- not
reportable. It took 5 seeds to reach t=3.6. Consistent with the rest of this file: 3 seeds
is the floor, not the standard, when a difference is near 2 points.

**Beyond accuracy, rim-centering is the more deployable input**: the rim is detected in
~94% of probed frames and needs no tracking, while the ball needs detection *plus*
association and resolves in only 20-35% of frames on raw broadcast footage. This dataset
cannot show that advantage -- only 7 of 2001 clips have ball coverage below 0.5 -- so the
robustness case rests on the deployment numbers, not on these results.

**This now runs on a real game** -- `scripts/shot_outcomes.py`, see the end-to-end section
below. That took two changes: the release model replaced the 5 s shot classifier as the
detector (the classifier flagged 93% of frames on continuous footage), and
`bed.shot_classification.outcome` slides this whole-clip model to recover the resolution
moment, which the training data never supervised.

**The remaining gap is validation.** Every number above comes from pre-cut clips whose shot
moment was already known, with rim arrivals from cached tracks. Nothing has scored this
model on continuous broadcast footage, where the rim track is built from sparse probes and
the window is positioned by a detector rather than by construction.

## Made-vs-missed: rim-centered inputs (Stage 1 built)

`data/processed/rim_clips_{full,aligned}/{made,missed}` — 2001 clips each, 320 px crops
centred on the rim, downscaled to 224. Built by `scripts/build_rim_clips.py` from cached
rim boxes + cached ball tracks; no re-detection, no manual labelling.

- **crop_px=320** chosen by rendering 256/360/480/640 and looking: at 480+ the rim is too
  small, at 256 long rim-outs leave frame. At 320 the rim is ~25 px and the ball ~14 px in
  the 224 output.
- **Rim centres are tracked per frame, then cleaned** (`data_prep/rim_boxes.py`), not held.
  The camera pans a median of 176 px per clip (p90 491), so a single held centre — what
  `build_hoop_features._pick_hoop` computes — is wrong on the moving-camera tail; but the
  raw per-frame box jumps hoops on 7.6% of clips, which would inject fake motion. On a
  static camera the cleaned track matches the held position to 4-6 px, so it is never worse.
- **Rim arrivals: 93.7% confident** (1874/2001 via `localize.find_rim_arrivals`), 6.3%
  fall back to closest-approach, 0 clips with no ball track. Ball coverage median 1.00,
  p10 0.86 — far better than the ~20-35% the registry warns about for broadcast footage,
  because these clips are pre-cut around the shot.
- Render verified: 0 undecodable, 0 blank, full median 156 frames (5.2 s @ 30 fps), aligned
  median 31 (~1.0 s = +/-0.5 s).

**A confound found while inspecting: 35% of the full-clip variant contains a scene cut,
against 5% of the aligned variant.** These are ~5 s broadcast highlights and many cut to a
replay or another angle, during which the rim crop points at nothing. So a win for the
aligned variant would have two candidate causes — 32 Hz vs 6.2 Hz sampling of the decisive
event, *and* avoiding cut contamination. Disentangle by repeating the comparison on the
cut-free subset before attributing it to temporal resolution.

## Inference window length: detection and timing want different values

Measured on 600 labelled clips (`scripts/eval_sliding_window_length.py`), sliding a window
across each clip at 1 s stride and predicting "shot" if any window fires:

| window | win/clip | acc | AUC | recall shot | recall no_shot |
|---|---|---|---|---|---|
| 1.50s | 4.1 | 0.528 | 0.775 | 0.063 | 0.993 |
| 2.50s | 3.1 | 0.631 | 0.899 | 0.273 | 0.990 |
| 3.50s | 2.1 | 0.828 | 0.965 | 0.683 | 0.973 |
| 4.53s | 1.1 | 0.942 | 0.986 | 0.903 | 0.980 |
| **5.00s** | 1.0 | **0.967** | **0.994** | 0.950 | 0.983 |

**Do not shorten the detection window.** The test is deliberately stacked for short
windows -- sliding guarantees the shot is inside *some* window, and max aggregation gives
a 1.5 s window four chances to fire against one for 5 s -- and they still collapse. AUC
falls with them, so this is lost discrimination, not a tunable operating point.

**But ~3.0-4.0 s is better for *timing* a shot that has already been detected.** Timing
does not need accuracy, it needs *contrast* between adjacent windows, and a window short
enough to sit in shot-free footage provides it. Swept over 9 lengths on the 7 shots of
finals2025 (`scripts/compare_release_windows.py`):

| window | mean edge | usable | min curve |
|---|---|---|---|
| 2.0s | 0.431 | 4/7 | 0.00 |
| 2.5s | 0.533 | 4/7 | 0.00 |
| 3.0s | 0.590 | 6/7 | 0.00 |
| 3.75s | **0.698** | 6/6 | 0.01 |
| 4.0s | 0.685 | 6/6 | 0.04 |
| 5.0s | 0.502 | 4/6 | 0.28 |

The peak is a **broad plateau, not a point**: every length from 3.0 to 4.0 s recovers 6
usable edges, and with 7 shots on one video the 0.05-0.10 spread in mean edge between them
is not resolvable. Treat 3.0-4.0 s as equivalent.

**The pipeline ships 5.0 s for detection and 3.0 s for timing**
(`locate_shots.py --release-window-sec`, default 3.0), which needs a second inference pass
around each shot rather than reusing the gate's cached windows. 3.0 s is picked from within
the plateau because it is the only setting that can even *attempt* every shot -- longer
windows need more footage before the first shot than exists. Effect on finals2025: usable
edges 4/7 -> 6/7, with shots 4 and 7 going from edge 0.026 / 0.015 (curves pinned at 0.99
by a neighbouring shot) to 0.891 / 0.727.

The trustworthy column is `min curve`, which rises monotonically with window length
(0.00 -> 0.28) across all 9 points. That is the contamination mechanism measured directly:
a longer window reaches further behind its trailing edge, is more likely to swallow a
neighbouring shot, and therefore less likely to ever reach an off-state. On finals2025
shot 7's 5 s search window provably contains shot 6, 5.77 s earlier.

Both ends of the range fail, for opposite reasons -- an edge needs a reliable off-state
*and* a reliable on-state. At 5 s the off-state fails (min curve 0.28, nothing to rise
from). At 1.5 s the on-state fails: shot recall is 6%, so the model barely fires even with
the shot in view, and the curve reaches 0.00 but never rises. Use this only *inside* an
already-detected shot; as a detector 3.5 s misses 32% of shots.

**A dataset defect worth knowing, and a claim about it that did NOT hold up.** 99.9% of
`no_shot` training clips are exactly 4.53 s (2 distinct durations across 1438 clips) while
shot clips span 4.53-6.00 s over 46 distinct durations -- duration alone nearly separates
the classes. Since 32 frames are sampled from whatever length the clip is, duration
reaches the model as apparent motion speed, so I proposed the model had learned
"slower motion => shot" and that this drove its over-firing on continuous footage.
**The data says that effect is small.** Feeding 4.53 s windows -- exactly the `no_shot`
length, which should trigger the shortcut hardest -- still recalls 90.3% of shots against
95.0% at 5 s. A ~5-point effect, not the mechanism. The real story is that the model needs
close to its full trained context and degrades smoothly without it.

**Method note.** The first version of this measurement used one fixed central window per
clip and reported far worse numbers (0.546 shot recall at 3.5 s vs 0.683 here). That was
an artifact: the rim arrival sits at a median 3.43 s of a 5.13 s clip, so a central 3.5 s
window contained the shot in only 68% of clips, and the model was scored wrong for
correctly answering "no shot". Always slide, or place the window on the known event.

## Frame attribution for shot timing: works, but finds the arrival, not the release

`bed.shot_classification.attribution` + `scripts/attribute_shot_frames.py`. Asks which
frames of a scored window drove the logit, by temporal occlusion (freeze each frame,
measure the logit drop) and Grad-CAM on SlowFast's fast pathway.

Motivation: the sliding-window rising edge needs an off-state, and on 3 of 7 shots a
neighbouring shot sits inside every window in the search range, pinning the curve at 0.99.
Attribution works inside one saturated window, so it should still answer there. **It did**
-- all 7 shots produced a result.

| measured against | occlusion peak, mean abs delta |
|---|---|
| geometric rim arrival | **0.74 s** (0.51 s excluding one outlier) |
| kinematic release | 1.61 s |

**It localises the rim arrival, not the release.** The model's decision is driven by the
ball reaching the hoop, independently confirming what the made/missed campaign found about
this model family.

**Not adopted, because it does not beat what already exists.** Release timing: worse than
the window edge (1.61 s vs ~1.04 s) and worse than kinematics. Arrival timing: ~0.7 s,
while the geometric estimate from ball track + rim detection is frame-accurate and far
cheaper. It also does not remove the ball dependency -- the shot classifier consumes
**ball-centered** crops, so attribution on it still needs the ball track.

Mean attribution concentration is **0.40** (1.0 = one frame carries the decision, 0.0 =
uniform), so the model spreads its decision across much of the window. That is the ceiling:
there is no sharp moment inside the model to extract.

**Grad-CAM passed the model-randomisation sanity check (r = 0.034) but is much worse than
occlusion** -- scattered peaks, lower concentration. If attribution is ever revisited, use
occlusion. Always run the sanity check first: saliency can look convincing while being
independent of the learned weights.

## Shot release detection: the shipped method

`scripts/release_detect.py` + `outputs/release_detect.mp4`. **The first result in this
project measured against human ground truth** rather than against another unvalidated
method: releases hand-labelled at frames 70, 458, 806, 1123, 1454, 1691, 1868 on
`videos/finals2025.mp4`, plus 1264 confirmed as a borderline shot and 1034 confirmed as
not a shot. It was later re-measured on 50 clips -- **read the next section before
trusting any number here**, since this video is where the rule was fitted.

    recall           7/7        false positives 1 (frame 1284)
    timing error     2.4 frames = 0.08 s mean, 6 frames max
    (the borderline 8th shot, frame 1264, is not detected)

Method, in order:

1. **Split at scene cuts; every window must lie entirely inside one segment.** A window
   straddling a cut shows two unrelated scenes and the model's output on it is meaningless.
   Use `bed.common.scene_cuts` (histogram + SSIM), never a histogram alone.
2. Slide the release model (`outputs/release_model`, 1.5 s ball-centred clips trained with
   the release at the window centre) at 0.1 s stride.
3. Take each run of **>= 5 strictly consecutive** windows above **0.5**.
4. Stamp the release at the **midpoint of the run** (`--placement middle`).

No rim, no kinematics: detection and timing both come from the curve. The only remaining
dependency is the ball track, which the model needs for its crops.

**A claim made here earlier was wrong and is retracted.** I reported that "4 of 7 releases
fall within 5 frames of a scene cut" and built an at-cut special case on it. Those were not
cuts. The histogram-only detector was firing on **camera flashes** (see
`bed.common.scene_cuts`); the real cuts on this clip are 187, 941, 1238, 1602 and none of
them is near a release. The correlation was real -- photographers fire when a player shoots
-- but the explanation was not. With correct cuts every labelled release is mid-segment and
the at-cut branch never fires at all.

**The model fires as soon as its window *ends* at the release**, so a response run begins
half a window early: measured first-above-threshold offsets were -21, -20, -26 frames
against a half-window of 22. Every placement estimator anchored to the *rising* side of a
run must add that offset; the shipped `middle` does not, because a midpoint is anchored to
both ends and the two offsets cancel.

**Bridging sub-threshold gaps was the bug that produced every false positive.** Allowing
up to 3 low windows inside a run chained isolated spikes into apparently-sustained
responses (875, 942, 1753). Requiring strictly consecutive windows removed all three
without costing recall.

**Smoothing the curve makes it worse** and is off by default (`--smooth-k 0`): it helps the
`edge` placement (2.7 -> 2.1 frames) but hurts `middle` (2.4 -> 3.3), since a midpoint
already averages the whole run and smoothing only blurs its endpoints.

**A false positive of this kind survives: a drive that never becomes a shot.** On
finals2025 with the shipped settings it lands at frame 1284; the same failure at
`--placement halfmax` lands at 1306, and the originally-studied case was 1034. P ~ 0.9 and
sustained past `consecutive >= 5`, so no threshold or run-length test touches it. A rim gate
would remove it -- every true release puts the ball within 50 px of the rim while 1034
stays 259 px away -- but a rim dependency is deliberately out of scope here, and no
ball-only substitute works: its post-release rise is 134 px, sitting *between* true
releases 458 (130 px) and 1264 (106 px), and peak height separates no better. The drive
genuinely looks like a shot in the ball's motion, which is presumably why the model fires.
The principled fix is training data: `no_shot` currently contains random windows of play
and no drives-that-stay-drives, so the model was never taught the distinction.

**Trust boundary.** Structural and expected to hold: cut-aware windowing, strictly
consecutive runs, the half-window offset, the 150 px rim threshold (taken from
`localize.py`, not fitted here). Fitted and known to move: the 0.5 threshold and the 2.0 s
separation. `min_consecutive` was re-measured on 50 clips and does not matter at all
(recall flat from 5 to 12) -- it only looked load-bearing on this one video.

## Release timing measured on 50 hand-labelled clips (the finals2025 result was overfit)

`data/ground_truth/shot_release_frames.json` -- 50 clips labelled by hand at 60 fps:
43 clean releases, 2 uncertain, 5 with no release at all. Chosen half at random and half
because the detector was uncertain on them, and scored separately. Tolerance +/-5 frames
(0.083 s), the labeller's stated precision. **Tracked in git.**

Detection and timing are separate questions and only the second one is hard.

**Detection is not the bottleneck; placement is.** The model fires at P >= 0.7 near
**25 of 25** random releases -- it never misses one. Every apparent timing miss is the
placement rule putting the timestamp outside tolerance, not the model failing to see the
shot.

All five placement estimators read the *same* run of consecutive above-threshold windows;
they differ only in where inside it the release is stamped. Reproduce with
`python3 scripts/optimize_release_rule.py` (curves are cached in `outputs/label_curves.json`,
so the sweep is seconds; pass `--refresh` to recompute them):

| placement | what it is | random recall @ +/-5 | mean err on hits |
|---|---|---|---|
| halfmax | rising crossing of half the run's OWN peak height, + half a window | **0.76** | 2.3 |
| edge | first above-threshold window, + half a window | 0.64 | 2.1 |
| **middle** (**shipped**) | midpoint of the run | **0.52** | 2.8 |
| centroid | probability-weighted centre of mass | 0.48 | 2.9 |
| start | first above-threshold window, no offset | 0.04 | 4.0 |
| peak | the highest window | 0.00 | - |

(thr 0.5, min_consecutive 5; targeted stratum scores 0.06-0.22 for every one of them.)

**`middle` ships, by the owner's explicit choice, and it is NOT the best by the numbers.**
Halfmax is 24 points better on the unbiased stratum. The decision was made after inspecting
`outputs/release_placement_compare.mp4` (built by `scripts/render_placement_compare.py`,
which draws both marker sets on one curve), which renders both on finals2025: there the two
agree on 4 of 7 shots and middle is 0.9 frames better (2.4 vs 3.3). **That video is the
weaker evidence** -- 7 shots, and middle was originally tuned on those same 7 -- but the
owner judged middle good enough and asked for it. Do not flip the default back without
asking; do use halfmax if you need the best timing you can get.

**Why the ordering comes out this way.** Measured offsets of the true release from each run
feature (frames @60 fps): start -40.5 (sd 32.5), peak -3.5 (sd 35.3), mid +1.5 (sd 23.0),
end +40.0 (sd 23.9), centroid -0.5 (sd 23.2). Mid and centroid are essentially *unbiased*
but carry sd ~23, far too noisy for a +/-5 tolerance -- which is why their mean error on
the shots they do hit (2.8) looks fine while their recall does not. Run length varies from
4 to 34 windows and that variation is what smears anything anchored to both ends. Halfmax
scales its level to each run's own height, so it depends on the rising side only.

**The +half-window offset is geometry, not tuning.** The model begins responding when its
window END reaches the release, so the rise precedes the event by half a window. Adding it
takes `start` from 0.04 to 0.64 -- the single largest effect in the table. The half-max
fraction, by contrast, is insensitive: 0.3 to 0.6 all score similarly.

**The 8/8 at 2.4 frames recorded earlier on finals2025 was overfit to 8 labels on one clip.**
`min_consecutive` also turns out not to matter (recall flat from 5 to 12), despite looking
load-bearing there.

**The hard cases are genuinely hard.** All 5 no-release clips fell in the targeted stratum,
and targeted clips (releases just after a cut, or occluded by another player) score 0.06-0.22
against 0.52-0.76. Never quote a single headline number across both strata.

Caveats: 8 of the 25 random clips were in the release model's training set, so these are
mildly optimistic; and false-positive counts in that table are high (5-14) because every
extra detection anywhere in a clip counts, including on the 5 clips with no release at all.

## The pipeline: `bed analyze`

**One command runs everything**: ball detection -> ball tracking -> rim detection -> scene
cuts -> shot release detection + timing -> made/missed + timing, with an optional rendered
video.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python3 -m bed.cli.__main__ analyze \
        --video videos/finals2025.mp4 --end 2013 \
        --output outputs/analysis.json --render outputs/analysis.mp4

`src/bed/pipeline/` holds it: `stages.py` (cached per-video artefacts), `events.py`
(releases and outcomes), `render.py`. Before this, that package was an empty
`__init__.py` and every orchestration path lived in `scripts/` -- two of which hardcoded
one video's cache directory and could not run on anything else.

### Memory: a full game does not fit, so `bed analyze` chunks

Every stage crops from frames repeatedly, so `load_frames` holds them in RAM. At 1920x1080
a frame is 6.2 MB, so the **16685-frame game7 would need 104 GB against 52 GB of machine
memory**. Long videos are therefore split into chunks of `--chunk-frames` (default 2500,
~15.6 GB at 1080p).

Each chunk is *loaded* with `CHUNK_OVERLAP_SEC = 8 s` of extra context on both sides but
*owns* only its core range, so an event is reported exactly once and always by a chunk that
had full context around it. **The binding constraint on the overlap is the made/missed
model, not the release model**: its window starts 5.2 s BEFORE the release and it searches
4 s forward plus ~1.8 s to place the label window. A shot detected 1 s from a chunk edge
would otherwise be scored against half a window of black.

`plan_chunks` guarantees the cores tile the range exactly once -- a gap silently loses
shots, an overlap reports them twice -- and that is pinned by unit tests rather than
inspection.

**Rendering is a separate command, `bed render`,** and it streams:

    python3 -m bed.cli.__main__ render --analysis outputs/analysis_game7_full.json \
        --output outputs/game7_shots.mp4

The annotation pass only ever touches frames in order, so unlike analysis it needs no
random access and holds nothing -- a full game renders in ~4 min at O(1) memory. Keeping it
separate also means a 56-minute analysis is never re-run just to change the video. The ball
overlay is reassembled from the per-chunk stage caches, so `--chunk-frames`/`--conf` must
match the analyze run (or pass `--no-ball`).

`bed analyze --render` still exists for single-chunk runs and errors on multi-chunk ones,
pointing at `bed render`.

**Stage caching** is keyed `<video stem>_<start>-<end>_c<conf>` under `outputs/cache/`,
the convention `scripts/locate_shots.py` established, so existing caches are picked up
rather than recomputed. Re-running with different event thresholds costs only the model
passes. `--refresh` recomputes.

`scripts/release_detect.py` and `scripts/shot_outcomes.py` are now thin wrappers over
`bed.pipeline.events` -- the first adds scoring against the hand labels, the second adds
diagnostic columns. They call the same code the pipeline does and cannot drift from it.
`scripts/locate_shots.py` still holds the older kinematic detector (rim arrival +
backtrack) and is NOT wired into `bed analyze`; run it directly if you want that route.

**Defaults are now the measured ones.** Three were stale and pointed at the losing option:
`bed track --fill` defaulted to `interp` (0.919) instead of `samurai` (0.951);
`bed classify-shots --backend` defaulted to `resnet_lstm` (0.8917) instead of the
production `slowfast` (0.9265); and its `--window-sec` was 6.0 where the trained and
measured value is 5.0. The release model is now in `configs/models_registry.yaml` as
`shot_detection.release_slowfast.v1` and lives in `models/`, not in gitignored `outputs/`.

### A latent bug the second-video test caught: stride truncation

`stride = int(stride_sec * fps)` truncates. A container reporting **29.993** fps instead of
30.0 turns `int(0.1 * 29.993)` into **2**, not 3 -- silently scanning 50% denser than
requested and putting the window grid on entirely different frames. Two files holding
*bit-identical* footage disagreed by 2-3 frames on every release for this reason alone; on
the windows they shared, the curve was identical to 4 decimal places. Now `round()`.

**Fixing it removed the false positive and cost 0.5 frames of timing**, on finals2025:

| | detections | recall | false positives | mean timing error |
|---|---|---|---|---|
| before (stride 2, wrong) | 8 | 7/7 | 1 (frame 1284) | 2.4 frames |
| **after (stride 3, correct)** | **7** | **7/7** | **0** | **2.9 frames** |

**The mechanism matters more than the numbers: `min_consecutive` counts WINDOWS, not
seconds**, so its strictness scales with the stride. At the buggy stride, 5 windows meant
0.33 s of sustained response; at the correct one it means 0.5 s. The drive-that-never-
becomes-a-shot produces only 2 consecutive windows at 0.1 s stride and is now filtered by
construction. If you ever change `--stride-sec`, `--min-consecutive` changes meaning with
it -- that coupling is a trap and expressing the threshold in seconds would be the real
fix.

Do not read "the false positive is solved" into this. It is one video, and the filter that
removes it is a duration threshold that a longer drive would still pass.

## End to end on a real game: release detection -> made/missed

`scripts/shot_outcomes.py` + `outputs/shot_outcomes.mp4`. Joins the two halves that were
built separately: the release model says *when* (`scripts/release_detect.py`), the
rim-centered SlowFast says *whether it went in* (`bed.shot_classification.outcome`). Two
timestamps per shot, from two models on two different crops -- ball-centered for the
release, rim-centered for the outcome.

On `videos/finals2025.mp4`, all 8 detections of the shipped release detector:

| release | vs hand label | call | p(made) | flight | edge |
|---|---|---|---|---|---|
| 64 | -6 frames | MADE | 0.79 | 1.20 s | 0.42 |
| 455 | -3 | MADE | 0.85 | 1.20 s | 0.56 |
| 812 | +6 | MADE | 0.76 | 1.47 s | 0.56 |
| 1122 | -1 | MADE | 0.72 | 1.60 s | 0.31 |
| 1455 | +1 | MADE | 0.90 | 1.60 s | 0.66 |
| 1693 | +2 | MISSED | 0.12 | 1.47 s | 0.28 |
| 1867 | -1 | MADE | 0.93 | 1.60 s | 0.77 |

**The outcome model looks like a shot verifier, which is a use it was not built for.** The
one false positive -- the drive that never becomes a shot, the failure no threshold or
run-length test on the release curve could remove -- is the minimum of BOTH columns that
have nothing to do with the release model: edge strength 0.10 against 0.29-0.75, and flight
0.67 s against 1.20-1.60 s. Both have a mechanism. Edge strength is how far the curve moved
off neutral, and no ball goes through the net on a drive, so nothing drives the step. A
0.67 s release-to-rim flight is too fast for a real jump shot.

**Do not turn that into a gate yet: it is one false positive on one video.** The honest
next step is to run this over more footage and see whether the separation survives, since
a rim-based verifier would reintroduce the rim dependency the release detector was
deliberately built without.

**None of the made/missed calls here are scored.** finals2025 has hand-labelled *release
frames* and no outcome labels, so 6-made/2-missed is unverified; 0.9350 was measured on
pre-cut clips, not continuous broadcast. Labelling outcomes on this clip is cheap (8 calls)
and would be the first real test of the model outside its training distribution.

## Possession: the next subsystem (start here)

**Goal: detect and track the player who has the ball.** The components exist and are
verified in isolation; the integration and all of the measurement do not.

### What already exists

`src/bed/possession/` (771 lines), all ported and verified against real footage:

| file | what it does |
|---|---|
| `state_machine.py` | the shared NONE -> CANDIDATE -> POSSESSOR skeleton |
| `bbox_state_machine.py` | predicate: ball centre inside a player's box |
| `pose_based.py` | predicate: wrist proximity (a closer proxy for holding it) |
| `sam_refinement.py` + `samurai_backend.py` | tighten a possessor box into a mask |
| `spans.py` | contiguous possession runs |
| `factory.py` | `select_strategy("bbox_state_machine" \| "pose_based")` |

`bed track-possession` runs a strategy over a video. Unit tests:
`tests/unit/test_possession.py`, `test_pose_possession.py`.

### The blocker recorded in Phase 3a has since disappeared — verify this first

Phase 3a found POSSESSOR was **unreachable**: the state machine needs N *consecutive*
frames of containment and "the detector resolves the ball in only ~20% of frames". That
number is now obsolete. With the shipped tracker (raw detections + SAMURAI gap-bridging)
the pipeline measured **80-100% of frames resolved per chunk, 90% over the full game7**
(18500/20525). The premise that made possession hard is gone.

**But do not just turn it on.** The reason coverage went from 20% to 90% is gap-filling,
and gap-filling has a measured false-positive rate of **1.000** — it invents a ball in
every genuinely-absent frame. For shot classification that barely mattered (a shifted crop
of a 360px window). **For possession it is the whole signal**: a fabricated ball position
inside the wrong player's box produces a confident, wrong possessor. Expect this to be the
dominant failure mode, and prefer the *raw* detections plus an explicit "no ball" state
over a filled track, at least until it is measured.

### What is missing

1. **No possession stage in the pipeline.** `bed analyze` never calls a tracker.
   `bed.pipeline.stages.players_by_frame` exists and caches `players.jsonl` specifically
   so this costs no re-detection — it is currently unused by anything.
2. **No ground truth, so nothing is measured.** There is no possession equivalent of
   `data/ground_truth/finals2025.jsonl`. Every claim about possession in this repo is
   "the code runs", never "it is right". Building a labelled clip is the highest-value
   first move, exactly as it was for ball tracking and release timing.
3. **No identity across frames.** Both strategies answer "which box has the ball *now*",
   returning a `Detection`, not a stable player ID. Tracking a possessor *through* an
   occlusion or a scene cut needs player re-identification, which does not exist here.
   `sam_refinement` can follow one player's mask through a segment and is the closest
   thing available.
4. **Scene cuts are not handled.** Possession cannot persist across a camera change, and
   nothing in `possession/` knows about `bed.common.scene_cuts`. The shot pipeline learned
   this the hard way — see the retracted camera-flash finding.

### Prototype sources, if you need to check what the original did

Left in place and untouched per the phase rules — **do not delete or "clean up"**:
`bed_pipeline/pipeline_players.py`, `bed_pipeline/pipeline_players_samurai.py`,
`bed_pose_pipeline/pipeline_players.py`, `bed_pose_pipeline/samurai_player_tracker.py`.
Superseded drafts are in `archive/possession_history/`. The port already extracted the
state machine from these (it was duplicated **four** times over); go back to them for
behaviour the port may have dropped, not to re-port them.

### Suggested order

Label a possession clip first (who has the ball, per frame, on a few hundred frames),
because every decision below depends on being able to score it. Then wire a possession
stage into `bed analyze` reusing the cached player boxes, compare bbox vs pose vs
raw-versus-filled ball on the labels, and only then consider re-identification.

Two conventions this repo has earned the hard way and that apply directly here: **3 seeds
is the floor when a difference is under ~1.5 points**, and **a number that only exists in
a chat transcript is not a result** — put it behind a committed script.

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

- **A number that only exists in a chat transcript is not a result.** The release
  placement comparison (halfmax vs middle vs edge) was originally run as ad-hoc inline
  Python and only its *conclusion* was written into CLAUDE.md and the commit message,
  while the committed `scripts/optimize_release_rule.py` still swept a narrower grid.
  Re-running the script months later gave a different answer and a different "BEST" line
  than the docs claimed. Two of the reported figures were also wrong: `edge` was recorded
  at 7% when the committed definition scores 0.64 — the 7% was actually the *raw run
  start* with no half-window offset, a different estimator that is now called `start`.
  Fix: any number that lands in CLAUDE.md must be reproducible by running a committed
  script, and the script's sweep must cover every option the docs compare.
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
