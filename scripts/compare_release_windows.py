#!/usr/bin/env python3
"""Does a SHORTER classifier window sharpen the release rising edge?

    PYTORCH_ENABLE_MPS_FALLBACK=1 python3 scripts/compare_release_windows.py

Timing the release from the classifier's rising edge needs windows that do *not* contain
a shot to score differently from ones that do. A 5 s window reaches 5 s behind its
trailing edge, and the edge search starts 4 s before the arrival, so the earliest window
covers `[arrival-9s, arrival-4s]`. Any other shot in that span keeps the curve high and
destroys the off-state. On finals2025 shot 7's search window provably contains shot 6
(5.77 s earlier), and its curve is flat at 0.99 with edge strength 0.01.

A shorter window reaches back less far and should be contaminated less often. The cost is
that the model was trained on ~5 s clips: shortening the window keeps the 32 sampled
frames but compresses their time span, which is off-distribution and may degrade the
classifier itself. Whether the reduced contamination outweighs that is measured here, not
argued.

Reported per window length: mean edge strength, how many shots clear a usable edge, and
agreement with the independent kinematic estimate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CACHE = Path("outputs/cache/finals2025_0-2013_c0.1")


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, default=Path("videos/finals2025.mp4"))
    ap.add_argument("--events", type=Path, default=Path("outputs/release_stride_1f.json"))
    ap.add_argument("--windows", type=str, default="1.5,2.5,3.5,5.0")
    ap.add_argument("--stride-sec", type=float, default=0.133)
    ap.add_argument("--search-back", type=float, default=4.0)
    ap.add_argument("--search-forward", type=float, default=0.5)
    ap.add_argument("--end", type=int, default=2013)
    ap.add_argument("--out", type=Path, default=Path("outputs/release_window_sweep.json"))
    return ap.parse_args()


def main() -> int:
    from bed.common.detections import read_jsonl
    from bed.common.video_io import VideoReader
    from bed.shot_classification.outcome import changepoint
    from bed.shot_classification.slowfast import SlowFastShotClassifier

    args = parse_args()
    events = json.loads(args.events.read_text())
    fps, shots = events["fps"], events["shots"]

    frames = []
    with VideoReader(args.video) as reader:
        for i, frame in enumerate(reader.frames()):
            if i >= args.end:
                break
            frames.append(frame)

    track = [None] * len(frames)
    for det in read_jsonl(CACHE / "ball_track.jsonl"):
        if 0 <= det.frame < len(frames):
            track[det.frame] = det

    classifier = SlowFastShotClassifier()
    lengths = [float(v) for v in args.windows.split(",")]
    results = {}

    for length in lengths:
        span = int(length * fps)
        print(f"\n=== window {length:.1f}s ===", flush=True)
        per_shot = {}
        for n, shot in enumerate(shots, 1):
            arrival = shot["window_end_frame"]
            first_end = max(span + 1, arrival - int(args.search_back * fps))
            last_end = min(len(frames), arrival + int(args.search_forward * fps))
            if last_end - first_end < 3 * int(args.stride_sec * fps):
                continue

            lo = first_end - span
            sub = classifier.classify_windows(
                frames[lo:last_end], track[lo:last_end], fps=fps,
                window_sec=length, stride_sec=args.stride_sec)
            if len(sub) < 4:
                continue
            edges = [w.end_frame + lo for w in sub]
            values = np.array([w.shot_prob for w in sub])
            index, strength = changepoint(values)
            frame = edges[min(index, len(edges) - 1)]
            per_shot[n] = {"release_time": frame / fps, "edge_strength": float(strength),
                           "delta": (frame - shot["release_frame"]) / fps,
                           "curve_min": float(values.min()), "curve_max": float(values.max())}
            print(f"  #{n}: {frame / fps:6.2f}s  edge {strength:.3f}  "
                  f"(kinematic {shot['release_time']:.2f}s, delta {per_shot[n]['delta']:+.2f}s)  "
                  f"curve {values.min():.2f}-{values.max():.2f}", flush=True)
        results[length] = per_shot

    print(f"\n{'window':<9}{'mean edge':>11}{'usable':>9}{'mean|delta|':>13}{'min curve':>11}")
    for length in lengths:
        rows = list(results[length].values())
        if not rows:
            continue
        usable = [r for r in rows if r["edge_strength"] >= 0.3]
        deltas = [abs(r["delta"]) for r in usable] or [float("nan")]
        print(f"{length:>6.1f}s  {np.mean([r['edge_strength'] for r in rows]):>10.3f}"
              f"{len(usable):>8}/{len(rows)}{np.nanmean(deltas):>12.2f}s"
              f"{np.mean([r['curve_min'] for r in rows]):>10.2f}")
    print("\nA lower 'min curve' means the classifier actually reaches an off-state "
          "somewhere in the\nsearch range, which is the precondition for the edge to exist "
          "at all.")

    args.out.write_text(json.dumps({str(k): v for k, v in results.items()}, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
