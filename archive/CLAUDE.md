# archive/

Historical snapshots from the original BED prototype, preserved for reference
during the ongoing reorganization (see the root `CLAUDE.md`). Nothing in this
directory is imported by `src/bed/` or any active code path.

- `pipeline_history/` — earlier drafts of the ball-detection/shot-classification
  pipeline (pre-ViT, pre-made/missed) that led to the current `bed_pipeline/pipeline.py`.
- `possession_history/` — earlier drafts of the player-detection/possession pipeline
  before the possession state machine existed or stabilized. **Relevant if you are
  working on possession**, which is the next subsystem: these are the drafts the
  `src/bed/possession/` port came from, alongside the still-in-place
  `bed_pipeline/pipeline_players.py` and `bed_pose_pipeline/pipeline_players.py`.
  Consult them for behaviour the port may have dropped, not to re-port them.
- `pipeline_slowfast_monolith/` — an abandoned attempt to merge ball+shot+player+
  possession+SlowFast-made/missed into one 2000+ line script. Never adopted; the
  prototype stayed with separate, composable scripts instead. Contains two distinct
  files (a `bed_pipeline` variant and a `bed_pose_pipeline` variant, the latter
  renamed `pipeline_slowfast_pose_variant.py` after an accidental overwrite during
  the move — see root `CLAUDE.md`'s "Mistakes made so far").
- `shot_classification_history/` — superseded training-script iterations for the
  shot/made-missed classifiers (earlier pooling heads, embedding-cache-based
  trainers superseded by on-the-fly-crop rewrites, an aborted 1-epoch run).
- `calibration_history/` — abandoned court-calibration work:
  - the classical line/edge-detection approach (`line_edge_detector.py` + 7 numbered
    copies, `find_court_keypoints.py`, `find_homografy.py`) — heavily iterated and
    never stabilized, superseded by the KaliCalib keypoint network in
    `src/bed/calibration/`;
  - `top_view_pipeline_broken_reimpl.py` — a from-scratch reimplementation of the
    KaliCalib network that **does not match the checkpoints it loads** (its own
    loader raises "Checkpoint/model mismatch looks large": the weights carry
    `deconv1..4` and a deeper `layer3` than it defines). It never worked. The ported
    module uses the real vendored definition from `third_party/KaliCalib` instead,
    which loads the same checkpoint with zero missing/unexpected keys;
  - duplicate visualization scripts.

**Do not delete anything here without explicit user confirmation** — it's kept
specifically so the reasoning/evolution behind the current code isn't lost, even
though none of it is meant to be ported forward as-is.
