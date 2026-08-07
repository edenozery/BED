#!/usr/bin/env python3
"""Measure tracking accuracy against hand-labeled ground truth.

Answers "how good is tracking, in absolute terms" -- what fraction of frames get the
ball right, and how far off when wrong -- and compares the three strategies on the
same footage.

    python3 scripts/eval_ball_tracking.py \
        --video videos/finals2025_25s.mp4 \
        --annotations data/ground_truth/finals2025.jsonl

Requires labels from scripts/label_ball_tracks.py. Detection runs once and is shared
across strategies, so the comparison isolates tracking rather than re-rolling
detection noise per strategy.

Reported per strategy:
  accuracy   of frames where the ball is visible, how often it was located within
             tolerance (default 2x the annotated ball radius)
  recall     of visible frames, how often any position was reported at all
  FP rate    of frames where the ball is NOT visible, how often one was reported
             anyway -- a tracker that always guesses scores well on recall and
             badly here, which is the point of tracking it separately
  error px   centre distance on frames where it reported and the ball was visible
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

from bed.common.detections import Detection
from bed.common.video_io import VideoReader
from bed.evaluation.ball_tracks import evaluate_tracking, read_annotations
from bed.tracking.factory import select_strategy
from bed.tracking.interpolation import interpolate_gaps

STRATEGIES = ["bytetrack", "offline_dp", "windowed_dp"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, nargs="+", required=True,
                        help="One or more videos; pair each with the matching --annotations")
    parser.add_argument("--annotations", type=Path, nargs="+", required=True,
                        help="Ground-truth JSONL per video, in the same order")
    parser.add_argument("--conf", type=float, default=0.10, help="Detector confidence threshold")
    parser.add_argument("--tolerance-radii", type=float, default=2.0,
                        help="Correct if within this many ball radii of the true centre")
    parser.add_argument("--max-gap", type=int, default=15, help="Gap-fill length (0 disables)")
    parser.add_argument("--strategies", nargs="+", default=STRATEGIES)
    parser.add_argument("--samurai", action="store_true",
                        help="Also evaluate SAMURAI gap-bridging against linear interpolation")
    return parser.parse_args()


def detect_clip(video: Path, last_frame: int, conf: float, need_embeddings: bool) -> List[List[Detection]]:
    """Detect once per clip; every strategy then scores the same detections, so
    differences between them measure tracking rather than re-rolled detection noise."""
    from bed.detection.ball import BallDetector
    from bed.shot_classification.resnet_lstm import ResNetLSTMShotClassifier

    detector = BallDetector(conf_threshold=conf)
    embedder = None
    candidates: List[List[Detection]] = []
    with VideoReader(video) as reader:
        for idx, frame in enumerate(reader.frames()):
            if idx > last_frame:
                break
            found = detector.detect(frame, frame_idx=idx)
            if need_embeddings and found:
                # windowed_dp gates transitions on appearance similarity, so it needs
                # embeddings the other strategies don't
                if embedder is None:
                    embedder = ResNetLSTMShotClassifier()
                for d in found:
                    d.embedding = embedder.embed(frame, d).tolist()
            candidates.append(found)
    return candidates


def main() -> int:
    args = parse_args()
    if len(args.video) != len(args.annotations):
        print(f"got {len(args.video)} videos but {len(args.annotations)} annotation files; "
              "pass them in matching order")
        return 1

    need_embeddings = "windowed_dp" in args.strategies
    clips = []
    for video, ann_path in zip(args.video, args.annotations):
        annotations = read_annotations(ann_path)
        if not annotations:
            print(f"skipping {video.name}: no annotations in {ann_path}")
            continue
        last_frame = max(a.frame for a in annotations)
        candidates = detect_clip(video, last_frame, args.conf, need_embeddings)
        visible = sum(1 for a in annotations if a.visible)
        print(f"{video.name}: {len(annotations)} labeled frames "
              f"({visible} visible, {len(annotations) - visible} not), "
              f"detected over {len(candidates)}")
        clips.append((candidates, annotations, video))

    if not clips:
        print("nothing to evaluate")
        return 1

    total = sum(len(a) for _, a, _ in clips)
    total_visible = sum(sum(1 for x in a if x.visible) for _, a, _ in clips)
    print(f"\npooled: {total} labeled frames across {len(clips)} clip(s), "
          f"{total_visible} visible / {total - total_visible} not visible\n")

    samurai_tracker = None
    if args.samurai:
        from bed.possession.samurai_backend import SamuraiTracker

        # built once and reused across every gap and strategy -- checkpoint loading
        # dominates the cost of a short gap
        samurai_tracker = SamuraiTracker()

    def fills_for(label, resolved, video):
        """Gap-filling variants of one resolved trajectory."""
        rows = []
        if not args.max_gap:
            return rows
        rows.append((f"{label} + interp-fill", interpolate_gaps(resolved, max_gap=args.max_gap)))
        if samurai_tracker is not None and video is not None:
            from bed.tracking.samurai_bridge import bridge_gaps_with_samurai

            rows.append((f"{label} + SAMURAI-fill", bridge_gaps_with_samurai(
                resolved, str(video), max_gap=args.max_gap, tracker=samurai_tracker)))
        return rows

    def rows_for(candidates, video=None):
        baseline = [max(c, key=lambda d: d.conf) if c else None for c in candidates]
        out = [("raw detections (no tracking)", baseline)]
        # raw detections + a filler, i.e. no frame-to-frame association at all --
        # worth isolating because the trackers have so far scored *below* raw
        out.extend(fills_for("raw", baseline, video))
        for name in args.strategies:
            resolved = select_strategy(name).track(candidates)
            out.append((name, resolved))
            out.extend(fills_for(name, resolved, video))
        return out

    # Pool every clip's frames into one sequence so the result is per-frame rather
    # than a mean of per-clip means (which would let a 30-frame clip outweigh a
    # 300-frame one). Frame indices are rebased by a running offset -- annotations
    # index into the prediction list, so without this clip 2's frame 0 would score
    # against clip 1's frame 0.
    # computed once per clip: rows_for may run SAMURAI, which is far too expensive
    # to invoke twice just to discover the row labels
    per_clip = [(rows_for(c, v), a, len(c)) for c, a, v in clips]
    labels = [name for name, _ in per_clip[0][0]]
    pooled = {name: ([], []) for name in labels}
    offset = 0
    for rows, annotations, n_frames in per_clip:
        for name, predictions in rows:
            preds, anns = pooled[name]
            preds.extend(predictions)
            anns.extend([
                type(a)(**{**vars(a), "frame": a.frame + offset}) for a in annotations
            ])
        offset += n_frames

    print(f"{'strategy':<34} {'acc':>6} {'recall':>7} {'FP':>6} {'med px':>7} {'p90 px':>7}")
    print("-" * 68)
    for name in labels:
        predictions, annotations = pooled[name]
        m = evaluate_tracking(predictions, annotations, tolerance_radii=args.tolerance_radii)
        print(f"{name:<34} {m.accuracy:>6.3f} {m.recall:>7.3f} {m.false_positive_rate:>6.3f} "
              f"{m.median_error_px:>7.1f} {m.p90_error_px:>7.1f}")
    print("\n(acc/recall are over frames where the ball IS visible; "
          "FP is over frames where it is not)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
