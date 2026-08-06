# archive/

Historical snapshots from the original BED prototype, preserved for reference
during the ongoing reorganization (see the root `CLAUDE.md`). Nothing in this
directory is imported by `src/bed/` or any active code path.

- `pipeline_history/` — earlier drafts of the ball-detection/shot-classification
  pipeline (pre-ViT, pre-made/missed) that led to the current `bed_pipeline/pipeline.py`.
- `possession_history/` — earlier drafts of the player-detection/possession pipeline
  before the possession state machine existed or stabilized.
- `pipeline_slowfast_monolith/` — an abandoned attempt to merge ball+shot+player+
  possession+SlowFast-made/missed into one 2000+ line script. Never adopted; the
  prototype stayed with separate, composable scripts instead. Contains two distinct
  files (a `bed_pipeline` variant and a `bed_pose_pipeline` variant, the latter
  renamed `pipeline_slowfast_pose_variant.py` after an accidental overwrite during
  the move — see root `CLAUDE.md`'s "Mistakes made so far").
- `shot_classification_history/` — superseded training-script iterations for the
  shot/made-missed classifiers (earlier pooling heads, embedding-cache-based
  trainers superseded by on-the-fly-crop rewrites, an aborted 1-epoch run).
- `calibration_history/` — abandoned iterations of the classical line/edge-detection
  court-calibration approach (7 numbered copies) and duplicate visualization scripts.

**Do not delete anything here without explicit user confirmation** — it's kept
specifically so the reasoning/evolution behind the current code isn't lost, even
though none of it is meant to be ported forward as-is.
