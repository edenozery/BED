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
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--conf", type=float, default=0.10, help="Detector confidence threshold")
    parser.add_argument("--tolerance-radii", type=float, default=2.0,
                        help="Correct if within this many ball radii of the true centre")
    parser.add_argument("--max-gap", type=int, default=15, help="Gap-fill length (0 disables)")
    parser.add_argument("--strategies", nargs="+", default=STRATEGIES)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    annotations = read_annotations(args.annotations)
    if not annotations:
        print(f"no annotations in {args.annotations}")
        return 1
    last_frame = max(a.frame for a in annotations)
    print(f"{len(annotations)} annotated frames (up to frame {last_frame})")

    # Detect once and reuse, so differences between strategies are the strategies
    from bed.detection.ball import BallDetector
    from bed.shot_classification.resnet_lstm import ResNetLSTMShotClassifier

    detector = BallDetector(conf_threshold=args.conf)
    embedder = None

    candidates: List[List[Detection]] = []
    with VideoReader(args.video) as reader:
        for idx, frame in enumerate(reader.frames()):
            if idx > last_frame:
                break
            found = detector.detect(frame, frame_idx=idx)
            if "windowed_dp" in args.strategies and found:
                # this strategy gates transitions on appearance similarity, so it
                # needs embeddings the others don't
                if embedder is None:
                    embedder = ResNetLSTMShotClassifier()
                for d in found:
                    d.embedding = embedder.embed(frame, d).tolist()
            candidates.append(found)
    print(f"detected over {len(candidates)} frames "
          f"({sum(1 for c in candidates if c)} with at least one candidate)\n")

    baseline = [max(c, key=lambda d: d.conf) if c else None for c in candidates]
    rows = [("raw detections (no tracking)", baseline)]
    for name in args.strategies:
        resolved = select_strategy(name).track(candidates)
        rows.append((name, resolved))
        if args.max_gap:
            rows.append((f"{name} + gap-fill", interpolate_gaps(resolved, max_gap=args.max_gap)))

    print(f"{'strategy':<30} {'acc':>6} {'recall':>7} {'FP':>6} {'med px':>7} {'p90 px':>7}")
    print("-" * 68)
    for name, predictions in rows:
        m = evaluate_tracking(predictions, annotations, tolerance_radii=args.tolerance_radii)
        print(f"{name:<30} {m.accuracy:>6.3f} {m.recall:>7.3f} {m.false_positive_rate:>6.3f} "
              f"{m.median_error_px:>7.1f} {m.p90_error_px:>7.1f}")
    print("\n(acc/recall are over frames where the ball IS visible; "
          "FP is over frames where it is not)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
