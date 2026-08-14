#!/usr/bin/env python3
"""Score release detection against the finals2025 hand labels.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python3 scripts/release_detect.py --render out.mp4

**This is an evaluation harness, not the pipeline.** The detection itself lives in
`bed.pipeline.events` and is run by `bed analyze`; this script calls exactly that code and
adds only the scoring against hand-labelled release frames, so the two can never drift.
It used to be a 443-line standalone implementation with a hardcoded cache path for one
video -- see git history if you need it.

Ground truth: releases hand-labelled on finals2025.mp4 at frames 70, 458, 806, 1123, 1454,
1691, 1868, plus 1264 as a borderline shot and 1034 as definitely not one. The larger and
more informative set is 50 labelled clips in `data/ground_truth/shot_release_frames.json`
-- use `scripts/optimize_release_rule.py` for that one, and prefer it when tuning: this
video is where the rule was originally fitted and its numbers are optimistic.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

TRUE_RELEASES = [70, 458, 806, 1123, 1454, 1691, 1868]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, default=Path("videos/finals2025.mp4"))
    ap.add_argument("--end", type=int, default=2013)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--min-consecutive", type=int, default=5,
                    help="Windows that must be consecutively above threshold. NOTE this "
                         "counts WINDOWS, not seconds, so its strictness depends on the "
                         "stride -- at 0.1 s stride, 5 windows means 0.5 s of sustained "
                         "response.")
    ap.add_argument("--placement", type=str, default="middle",
                    choices=["middle", "halfmax", "centroid", "edge", "start", "peak"],
                    help="Where in a run the release sits. 'middle' ships BY THE OWNER'S "
                         "CHOICE, not by the numbers: on 25 random hand-labelled clips "
                         "halfmax scores 0.76 within +/-5 frames against middle's 0.52. "
                         "Do not flip the default -- see CLAUDE.md.")
    ap.add_argument("--stride-sec", type=float, default=0.1)
    ap.add_argument("--tolerance-frames", type=int, default=30)
    ap.add_argument("--no-outcome", action="store_true",
                    help="Skip made/missed, scoring release detection only")
    ap.add_argument("--render", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("outputs/release_detect.json"))
    return ap.parse_args()


def main() -> int:
    from bed.pipeline import events as ev
    from bed.pipeline import stages

    args = parse_args()
    ctx = stages.load_frames(args.video, end=args.end)
    print(f"{len(ctx)} frames @ {ctx.fps:.2f} fps   cache {ctx.cache}")
    cuts = stages.scene_cuts(ctx)
    print(f"scene cuts: {cuts}")

    releases, plan, probs = ev.detect_releases(
        ctx, threshold=args.threshold, min_consecutive=args.min_consecutive,
        placement=args.placement, stride_sec=args.stride_sec)

    events = [ev.ShotEvent(release=r) for r in releases]
    if not args.no_outcome and releases:
        events = ev.classify_outcomes(ctx, releases)

    print(f"\n{'detected':>9}{'prob':>7}   nearest true release")
    errors, matched = [], set()
    for event in events:
        frame = event.release.frame
        nearest = min(TRUE_RELEASES, key=lambda t: abs(t - frame))
        delta = frame - nearest
        hit = abs(delta) <= args.tolerance_frames
        if hit:
            matched.add(nearest)
            errors.append(abs(delta))
        print(f"{frame:>9}{event.release.probability:>7.2f}   {nearest:>4} "
              f"(d={delta:+5d} frames = {delta / ctx.fps:+.2f}s) {'HIT' if hit else ''}")

    false_positives = [e.release.frame for e in events
                       if all(abs(e.release.frame - t) > args.tolerance_frames
                              for t in TRUE_RELEASES)]
    print(f"\nrecall {len(matched)}/{len(TRUE_RELEASES)} within {args.tolerance_frames} "
          f"frames ({args.tolerance_frames / ctx.fps:.2f}s)")
    print(f"false positives: {len(false_positives)} {false_positives if false_positives else ''}")
    if errors:
        print(f"timing error on hits: mean {sum(errors) / len(errors):.1f} frames "
              f"({sum(errors) / len(errors) / ctx.fps:.2f}s), max {max(errors)}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({
        "video": str(args.video), "fps": ctx.fps, "cuts": cuts,
        "true_releases": TRUE_RELEASES,
        "detections": [e.to_dict() for e in events],
        "curve": [{"frame": int(c), "prob": round(float(p), 4)}
                  for (c, _a), p in zip(plan, probs)],
    }, indent=1))
    print(f"wrote {args.out}")

    if args.render:
        from bed.pipeline.render import render_analysis

        render_analysis(args.render, ctx, stages.ball_by_frame(ctx), events, cuts,
                        plan, probs, args.threshold)
        print(f"wrote {args.render}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
