#!/usr/bin/env python3
"""Made/missed for every detected release, with the diagnostic columns.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python3 scripts/shot_outcomes.py --render out.mp4

**This is a diagnostic view, not the pipeline.** `bed analyze` runs the same thing; this
script exists for the extra columns (edge strength, flight time, distance to the nearest
hand-labelled release) that are useful when inspecting a run but noise in normal output.

Everything it calls lives in `bed.pipeline.events`, so it cannot drift from the pipeline.

**Not scored.** finals2025 has hand-labelled release frames but no made/missed labels, so
the outcome column here is unverified on this footage; 0.9350 was measured on pre-cut
clips. Treat this as inspection, not evaluation.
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
    ap.add_argument("--placement", type=str, default="middle")
    ap.add_argument("--stride-sec", type=float, default=0.125,
                    help="Sliding stride for the outcome curve. The step resolves within "
                         "0.125 s, so a finer stride buys no timing precision.")
    ap.add_argument("--search-sec", type=float, default=4.0)
    ap.add_argument("--min-edge", type=float, default=0.10,
                    help="Below this the curve never left neutral, so no outcome entered "
                         "the window and the call is unreliable.")
    ap.add_argument("--render", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("outputs/shot_outcomes.json"))
    return ap.parse_args()


def main() -> int:
    from bed.pipeline import events as ev
    from bed.pipeline import stages

    args = parse_args()
    ctx = stages.load_frames(args.video, end=args.end)
    print(f"{len(ctx)} frames @ {ctx.fps:.2f} fps   cache {ctx.cache}")
    cuts = stages.scene_cuts(ctx)

    releases, plan, probs = ev.detect_releases(ctx, placement=args.placement)
    print(f"{len(releases)} detected releases: {[r.frame for r in releases]}\n")

    events = ev.classify_outcomes(ctx, releases, stride_sec=args.stride_sec,
                                  search_sec=args.search_sec)

    print(f"{'release':>8}{'t':>8}   {'call':<7}{'p(made)':>9}{'resolved':>10}"
          f"{'flight':>8}{'edge':>7}   notes")
    records = []
    for event in events:
        release, outcome = event.release, event.outcome
        if outcome is None:
            print(f"{release.frame:>8}{release.time:>7.2f}s   -- too close to the video end")
            continue
        flight = outcome.resolution_time - release.time
        notes = []
        if not outcome.timing_reliable:
            notes.append("timing contaminated by a previous play")
        if outcome.edge_strength < args.min_edge:
            notes.append("weak edge: no outcome entered the window")
        nearest = min((abs(release.frame - t) for t in TRUE_RELEASES), default=None)
        if nearest is not None and nearest > 30:
            notes.append("no hand-labelled release nearby (likely a false positive)")
        print(f"{release.frame:>8}{release.time:>7.2f}s   "
              f"{'MADE' if outcome.made else 'MISSED':<7}{outcome.probability:>9.3f}"
              f"{outcome.resolution_time:>9.2f}s{flight:>7.2f}s"
              f"{outcome.edge_strength:>7.2f}   {'; '.join(notes)}")
        records.append({**event.to_dict(), "near_labelled_release": nearest})

    scored = [e for e in events if e.outcome is not None]
    made = sum(1 for e in scored if e.outcome.made)
    print(f"\n{made} made / {len(scored) - made} missed over {len(scored)} shots")
    print("NOT SCORED: finals2025 has no made/missed ground truth.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"video": str(args.video), "fps": ctx.fps,
                                    "shots": records}, indent=1))
    print(f"wrote {args.out}")

    if args.render:
        from bed.pipeline.render import render_analysis

        render_analysis(args.render, ctx, stages.ball_by_frame(ctx), events, cuts,
                        plan, probs, 0.5)
        print(f"wrote {args.render}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
