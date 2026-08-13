#!/usr/bin/env python3
"""Detect shots and time each one to the frame the shooter released the ball.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python3 scripts/locate_shots.py \
        --video videos/finals2025.mp4 --render outputs/shot_releases.mp4

Where `run_full_pipeline.py` paints a red border across every frame a positive
5-second window covers, this reduces the same evidence to a list of discrete events
with one release frame each (see `bed.shot_classification.localize` for why the
window classifier alone cannot do that).

Everything before the localiser is **cached per video** under `--cache-dir`, keyed by
frame range and detector confidence: ball detection, the SAMURAI-bridged ball track,
player boxes, and the sliding-window probabilities. The first run is slow (minutes),
after which tuning thresholds is seconds. Pass `--refresh` to recompute.

The MPS fallback is required: SlowFast's max_pool3d_with_indices has no Metal kernel.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from bed.common.detections import Detection, read_jsonl, write_jsonl
from bed.common.video_io import VideoReader

WINDOW_RELEASE = (255, 200, 0)
MADE = (0, 220, 0)
MISSED = (0, 0, 255)
BALL_DETECTED = (0, 255, 0)
BALL_TRACKED = (255, 0, 255)
POSSESSOR = (255, 255, 0)
RELEASE = (0, 165, 255)
SHOT = (0, 0, 255)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=2000)
    ap.add_argument("--conf", type=float, default=0.10)
    ap.add_argument("--cache-dir", type=Path, default=Path("outputs/cache"))
    ap.add_argument("--refresh", action="store_true", help="Recompute cached stages")
    ap.add_argument("--stride-sec", type=float, default=0.1,
                    help="Sliding-window stride. Fine strides only sharpen the gate, "
                         "not the release time, which comes from the ball track.")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--min-separation-sec", type=float, default=1.5)
    ap.add_argument("--min-ascent-frames", type=int, default=None)
    ap.add_argument("--min-ascent-speed", type=float, default=None,
                    help="px/sec at 1080p the ball must rise to count as a launch")
    ap.add_argument("--min-rise-px", type=float, default=None,
                    help="total px at 1080p a launch must gain (separates shots from dribbles)")
    ap.add_argument("--ignore-scene-cuts", action="store_true",
                    help="Do not break the ball track at camera changes (fabricates launches)")
    ap.add_argument("--no-rim-gate", action="store_true",
                    help="Skip the requirement that the ball reach the hoop after a launch")
    ap.add_argument("--max-rim-distance", type=float, default=None,
                    help="px at 1080p the ball must come within of the rim after launch")
    ap.add_argument("--rim-probe-stride", type=int, default=5)
    ap.add_argument("--drop-peak-only", action="store_true",
                    help="Discard events with no kinematic support (accurate only to ~+/-2.5s)")
    ap.add_argument("--release-stride-frames", type=int, default=None,
                    help="Stride (in frames) for the release rising-edge search only. The "
                         "shot GATE keeps using --stride-sec, so varying this changes the "
                         "edge resolution without changing which shots are detected.")
    ap.add_argument("--no-window-release", action="store_true",
                    help="Skip the window rising-edge release estimate.")
    ap.add_argument("--release-window-sec", type=float, default=3.0,
                    help="Window length for the release TIMING pass. Detection wants 5.0s "
                         "(AUC 0.994) but timing wants ~3-4s: at 5s a neighbouring shot is "
                         "always inside the window so the curve never reaches an off-state "
                         "(min prob 0.28) and there is no edge to find. Set 0 to reuse the "
                         "gate's cached windows instead of running a second pass.")
    ap.add_argument("--release-stride-sec", type=float, default=0.133)
    ap.add_argument("--release-search-back", type=float, default=4.0)
    ap.add_argument("--no-outcome", action="store_true",
                    help="Skip made/missed classification of each detected shot")
    ap.add_argument("--outcome-stride", type=float, default=0.125,
                    help="Sliding-window stride for timing the make. The probability "
                         "step resolves within 0.125s, so finer buys nothing.")
    ap.add_argument("--render", type=Path, default=None)
    ap.add_argument("--json", type=Path, default=None)
    return ap.parse_args()


def _cache_key(args: argparse.Namespace) -> str:
    return f"{args.video.stem}_{args.start}-{args.end}_c{args.conf}"


def load_stages(args: argparse.Namespace):
    """Detect / track / possess, reusing cached results where possible."""
    from bed.detection.ball import BallDetector
    from bed.detection.player import PlayerDetector
    from bed.tracking.pipeline import resolve_ball_track

    cache = args.cache_dir / _cache_key(args)
    cache.mkdir(parents=True, exist_ok=True)
    ball_path, player_path, track_path = (cache / "ball_raw.jsonl",
                                          cache / "players.jsonl",
                                          cache / "ball_track.jsonl")

    frames: List[np.ndarray] = []
    with VideoReader(args.video) as reader:
        src_fps = reader.fps
        for idx, frame in enumerate(reader.frames()):
            if idx >= args.end:
                break
            if idx >= args.start:
                frames.append(frame)
    print(f"    {len(frames)} frames @ {src_fps:.2f} fps", flush=True)

    have_cache = all(p.exists() for p in (ball_path, player_path, track_path))
    if have_cache and not args.refresh:
        print("    using cached detections + track", flush=True)
        ball_raw, players_flat, track_flat = (read_jsonl(p) for p in (ball_path, player_path, track_path))
    else:
        print("    detecting ball + players ...", flush=True)
        ball_detector, player_detector = BallDetector(conf_threshold=args.conf), PlayerDetector()
        ball_raw, players_flat = [], []
        for i, frame in enumerate(frames):
            ball_raw.extend(ball_detector.detect(frame, frame_idx=i))
            players_flat.extend(player_detector.detect_players(frame, frame_idx=i))
        write_jsonl(ball_raw, ball_path)
        write_jsonl(players_flat, player_path)

        print("    resolving ball track (raw + SAMURAI) ...", flush=True)
        by_frame: List[List[Detection]] = [[] for _ in frames]
        for det in ball_raw:
            by_frame[det.frame].append(det)
        resolved = resolve_ball_track(by_frame, video_path=str(args.video))
        track_flat = [d for d in resolved if d is not None]
        write_jsonl(track_flat, track_path)

    detected_frames = {d.frame for d in ball_raw}
    ball_track: List[Optional[Detection]] = [None] * len(frames)
    for det in track_flat:
        if 0 <= det.frame < len(frames):
            ball_track[det.frame] = det
    players_by_frame: List[List[Detection]] = [[] for _ in frames]
    for det in players_flat:
        if 0 <= det.frame < len(frames):
            players_by_frame[det.frame].append(det)

    filled = {i for i, d in enumerate(ball_track) if d is not None} - detected_frames
    print(f"    ball in {sum(1 for d in ball_track if d)}/{len(frames)} frames "
          f"({len(filled)} filled by tracker)", flush=True)
    return frames, src_fps, ball_track, players_by_frame, filled, cache


def load_rim_track(args, cache) -> dict:
    """Rim centre per probed frame, cached.

    Probed every `--rim-probe-stride` frames rather than per frame: the hoop only
    moves as the camera pans, so a sparse probe plus nearest-frame lookup is
    equivalent and ~5x cheaper. Unlike `build_hoop_features._pick_hoop`, this does NOT
    collapse to a single position for the whole video -- that assumes a static camera,
    and broadcast footage pans between two baskets.
    """
    path = cache / f"rim_s{args.rim_probe_stride}.json"
    if path.exists() and not args.refresh:
        return {int(k): v for k, v in json.loads(path.read_text()).items()}

    from bed.common.registry import ModelRegistry
    from bed.data_prep.build_hoop_features import _resolve_rim_class_ids
    from bed.detection.yolo_backend import TiledYoloDetector

    print("    detecting rim ...", flush=True)
    entry = ModelRegistry().get("detection", "rim_detector")
    detector = TiledYoloDetector(weights=str(entry.path), tiled=False)
    rim_classes = _resolve_rim_class_ids(detector)

    found: dict = {}
    cap = cv2.VideoCapture(str(args.video))
    index = 0
    kept = 0
    while kept < args.end - args.start:
        ok, frame = cap.read()
        if not ok:
            break
        if index >= args.start:
            if kept % args.rim_probe_stride == 0:
                hits = [d for d in detector.detect(frame, frame_idx=kept) if d.cls in rim_classes]
                if hits:
                    best = max(hits, key=lambda d: d.conf)
                    found[kept] = [best.center[0], best.center[1]]
            kept += 1
        index += 1
    cap.release()

    path.write_text(json.dumps(found))
    return found


def load_windows(args, frames, ball_track, src_fps, cache):
    """Sliding-window shot probabilities, cached by stride."""
    from bed.shot_classification.base import ShotResult

    path = cache / f"windows_s{args.stride_sec}.json"
    if path.exists() and not args.refresh:
        print("    using cached window scores", flush=True)
        return [ShotResult(**row) for row in json.loads(path.read_text())]

    from bed.shot_classification.slowfast import SlowFastShotClassifier

    print(f"    scoring windows (stride {args.stride_sec}s) ...", flush=True)
    windows = SlowFastShotClassifier().classify_windows(
        frames, ball_track, fps=src_fps, stride_sec=args.stride_sec, threshold=args.threshold)
    path.write_text(json.dumps([vars(w) for w in windows]))
    return windows


#: Borders are thin on purpose. At 20 px they swallowed the labels near the frame edge
#: and made the overlay unreadable; the colour only has to be noticeable, not dominant.
BORDER_PX = 6


def draw_label(canvas, text, origin, colour, scale=1.0, thickness=2, pad=8):
    """Text on a filled dark plate, so it stays legible over any court background.

    Plain putText over broadcast footage is often unreadable -- white jerseys, the
    painted key, crowd. The plate guarantees contrast wherever the label lands.
    """
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = origin
    cv2.rectangle(canvas, (x - pad, y - th - pad), (x + tw + pad, y + base + pad), (0, 0, 0), -1)
    cv2.rectangle(canvas, (x - pad, y - th - pad), (x + tw + pad, y + base + pad), colour, 2)
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thickness)
    return tw + 2 * pad


def render(args, frames, ball_track, possessors, filled, events, curve, src_fps, outcomes=None,
           window_release=None):
    height, width = frames[0].shape[:2]
    args.render.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.render), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (width, height))

    flash = int(0.4 * src_fps)  # hold the release marker long enough to see at speed
    by_frame = {e.release_frame: e for e in events}

    for i, frame in enumerate(frames):
        canvas = frame.copy()
        active = [e for e in events if 0 <= i - e.release_frame < flash]
        if active:
            cv2.rectangle(canvas, (0, 0), (width - 1, height - 1), RELEASE, BORDER_PX)

        possessor = possessors[i]
        if possessor is not None:
            x1, y1, x2, y2 = (int(v) for v in possessor.bbox)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), POSSESSOR, 3)
            cv2.putText(canvas, "POSSESSOR", (x1, max(24, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, POSSESSOR, 2)

        det = ball_track[i]
        if det is not None:
            colour = BALL_TRACKED if i in filled else BALL_DETECTED
            cx, cy = (int(v) for v in det.center)
            cv2.circle(canvas, (cx, cy), 34, colour, 3)

        # probability curve strip: shows the gate, and how coarse it is
        strip_y, strip_h = height - 70, 50
        cv2.rectangle(canvas, (0, strip_y), (width, height), (0, 0, 0), -1)
        pts = [(int(x * width / len(curve)), int(strip_y + strip_h * (1 - curve[x])))
               for x in range(0, len(curve), max(1, len(curve) // width))]
        for a, b in zip(pts, pts[1:]):
            cv2.line(canvas, a, b, (200, 200, 200), 1)
        for event in events:
            ex = int(event.release_frame * width / len(curve))
            cv2.line(canvas, (ex, strip_y), (ex, height), RELEASE, 2)
        cur_x = int(i * width / len(curve))
        cv2.line(canvas, (cur_x, strip_y), (cur_x, height), (255, 255, 255), 1)

        cv2.rectangle(canvas, (0, 0), (width, 60), (0, 0, 0), -1)
        cv2.putText(canvas, f"frame {args.start + i}  t={i / src_fps:5.2f}s  p={curve[i]:.2f}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        if active:
            e = active[0]
            draw_label(canvas, f"SHOT #{events.index(e) + 1}  {e.evidence}  p={e.confidence:.2f}",
                       (520, 42), RELEASE, scale=0.9, thickness=2)
        if i in by_frame:
            draw_label(canvas, "RELEASE (kinematic)", (width // 2 - 300, 150), RELEASE,
                       scale=1.4, thickness=3)

        # The window-edge estimate, drawn only where the classifier actually had an
        # off-state to step out of. A weak edge means the curve was saturated or noisy
        # and the number is meaningless, so it is not painted at all.
        if window_release:
            for wr in window_release.values():
                if wr["edge_strength"] < 0.3:
                    continue
                if 0 <= i - wr["release_frame"] < flash:
                    draw_label(canvas, f"RELEASE (windows)  edge={wr['edge_strength']:.2f}",
                               (width // 2 - 300, 240), WINDOW_RELEASE, scale=1.4, thickness=3)

        # Outcome is shown from the frame the ball resolved at the rim onward, never
        # before: the classifier is at chance until the outcome enters its window, so
        # painting a verdict at release time would show a number that does not exist yet.
        if outcomes:
            shown = [(ev, outcomes[ev.release_frame]) for ev in events
                     if ev.release_frame in outcomes
                     and 0 <= i - outcomes[ev.release_frame].resolution_frame < int(2.0 * src_fps)]
            if shown:
                ev, oc = shown[0]
                colour = MADE if oc.made else MISSED
                verdict = "MADE" if oc.made else "MISSED"
                text = f"{verdict}  p={oc.probability:.2f}"
                if not oc.timing_reliable:
                    text += "  (timing unreliable)"
                cv2.rectangle(canvas, (0, 0), (width - 1, height - 1), colour, BORDER_PX)
                # placed above the probability strip so the two never overlap
                draw_label(canvas, text, (40, height - 110), colour, scale=1.6, thickness=4)
        legend = [("ball detected", BALL_DETECTED), ("ball tracked", BALL_TRACKED),
                  ("possessor", POSSESSOR), ("shot release", RELEASE),
                  ("made", MADE), ("missed", MISSED), ("release (windows)", WINDOW_RELEASE)]
        step = max(140, min(240, (width - 40) // len(legend)))
        for j, (text, colour) in enumerate(legend):
            cv2.putText(canvas, text, (20 + j * step, height - 82),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
        writer.write(canvas)
    writer.release()
    print(f"    wrote {args.render}", flush=True)


def main() -> int:
    args = parse_args()
    from bed.possession.factory import select_strategy as select_possession
    from bed.possession.spans import spans_from_possessors
    from bed.shot_classification.localize import locate_shots, probability_curve

    print("1/5 loading video + detections", flush=True)
    frames, src_fps, ball_track, players_by_frame, filled, cache = load_stages(args)

    print("2/5 possession", flush=True)
    tracker = select_possession("bbox_state_machine", fps=src_fps)
    possessors = [tracker.update(b, p) for b, p in zip(ball_track, players_by_frame)]
    spans = spans_from_possessors(possessors)
    print(f"    {len(spans)} span(s)", flush=True)

    print("3/5 window scores", flush=True)
    windows = load_windows(args, frames, ball_track, src_fps, cache)
    positive = sum(1 for w in windows if w.shot_prob >= args.threshold)
    print(f"    {positive}/{len(windows)} windows >= {args.threshold}", flush=True)

    scene_cuts: List[int] = []
    if not args.ignore_scene_cuts:
        from bed.common.scene_cuts import detect_scene_cuts

        cuts_path = cache / "scene_cuts.json"
        if cuts_path.exists() and not args.refresh:
            scene_cuts = json.loads(cuts_path.read_text())
        else:
            scene_cuts = detect_scene_cuts(args.video, start_frame=args.start,
                                           max_frames=args.end - args.start)
            cuts_path.write_text(json.dumps(scene_cuts))
        print(f"    {len(scene_cuts)} scene cut(s): {scene_cuts}", flush=True)

    rim_positions = None
    if not args.no_rim_gate:
        rim_positions = load_rim_track(args, cache)
        print(f"    rim located in {len(rim_positions)} probed frames", flush=True)

    print("4/5 locating releases", flush=True)
    tuned = {k: v for k, v in (
        ("min_ascent_frames", args.min_ascent_frames),
        ("min_ascent_px_per_sec", args.min_ascent_speed),
        ("min_rise_px", args.min_rise_px),
    ) if v is not None}
    events = locate_shots(
        windows, ball_track, fps=src_fps, frame_height=frames[0].shape[0],
        possession_spans=spans, threshold=args.threshold,
        min_separation_sec=args.min_separation_sec,
        scene_cuts=scene_cuts, rim_positions=rim_positions, **tuned,
    )
    if args.drop_peak_only:
        events = [e for e in events if e.evidence != "peak_only"]

    print(f"\n    {len(events)} shot(s):", flush=True)
    for n, e in enumerate(events, 1):
        rim = f"rim {e.rim_distance:5.0f}px" if e.rim_distance is not None else "rim   n/a"
        flag = "" if e.timing_reliable else "   [timing unreliable]"
        print(f"      #{n:2d}  t={e.release_time:6.2f}s  frame {e.release_frame:5d}  "
              f"p={e.confidence:.3f}  {rim}  {e.evidence}{flag}", flush=True)
    by_evidence: dict = {}
    for e in events:
        by_evidence[e.evidence] = by_evidence.get(e.evidence, 0) + 1
    print(f"    evidence: {by_evidence}\n", flush=True)

    window_release = {}
    if not args.no_window_release and events:
        from bed.shot_classification.localize import release_from_curve, release_from_window_edge

        print("4a/5 timing releases from the window rising edge", flush=True)
        timing_clf = None
        if args.release_window_sec > 0:
            from bed.shot_classification.slowfast import SlowFastShotClassifier

            timing_clf = SlowFastShotClassifier()
            print(f"    timing window {args.release_window_sec:.2f}s "
                  f"(gate uses {5.0:.1f}s), stride {args.release_stride_sec:.3f}s", flush=True)

        print(f"      {'#':>2}  {'kinematic':>10} {'windows':>9} {'delta':>8}  {'edge':>6}", flush=True)
        for n, event in enumerate(events, 1):
            arrival = event.window_end_frame
            if timing_clf is None:
                found = release_from_window_edge(windows, arrival, src_fps)
                if found is None:
                    continue
                frame, strength = found[0], found[1]
                curve_vals, edges = found[2], found[3]
            else:
                span = int(args.release_window_sec * src_fps)
                stride = max(1, int(args.release_stride_sec * src_fps))
                first_end = max(span + 1, arrival - int(args.release_search_back * src_fps))
                last_end = min(len(frames), arrival + int(0.5 * src_fps))
                if last_end - first_end < 3 * stride:
                    continue
                lo = first_end - span
                sub = timing_clf.classify_windows(
                    frames[lo:last_end], ball_track[lo:last_end], fps=src_fps,
                    window_sec=args.release_window_sec, stride_sec=args.release_stride_sec)
                if len(sub) < 4:
                    continue
                edges = [w.end_frame + lo for w in sub]
                curve_vals = [w.shot_prob for w in sub]
                frame, strength = release_from_curve(curve_vals, edges)

            window_release[event.release_frame] = {
                "release_frame": frame, "release_time": frame / src_fps,
                "edge_strength": round(strength, 4),
                "window_sec": args.release_window_sec,
                "delta_vs_kinematic": round((frame - event.release_frame) / src_fps, 3),
                "curve": [round(float(v), 4) for v in curve_vals], "curve_frames": list(edges),
            }
            print(f"      {n:2d}  {event.release_time:9.2f}s {frame / src_fps:8.2f}s "
                  f"{(frame - event.release_frame) / src_fps:+7.2f}s  {strength:6.3f}"
                  + ("" if strength >= 0.3 else "   [no usable edge]"), flush=True)
        if window_release:
            usable = [v for v in window_release.values() if v["edge_strength"] >= 0.3]
            deltas = [abs(v["delta_vs_kinematic"]) for v in usable]
            print(f"    {len(usable)}/{len(window_release)} usable edges"
                  + (f", mean |delta| {np.mean(deltas):.2f}s" if deltas else ""), flush=True)

    outcomes = {}
    if not args.no_outcome and events:
        print("4b/5 classifying made/missed", flush=True)
        from bed.shot_classification.outcome import ShotOutcomeClassifier, rim_track_from_sparse

        rim_track = rim_track_from_sparse(rim_positions or {}, len(frames))
        if rim_track is None:
            print("    no rim track -- skipping outcomes", flush=True)
        else:
            classifier = ShotOutcomeClassifier()
            for n, event in enumerate(events, 1):
                outcome = classifier.classify_shot(frames, rim_track, event.release_frame,
                                                   src_fps, stride_sec=args.outcome_stride)
                if outcome is None:
                    continue
                outcomes[event.release_frame] = outcome
                print(f"      #{n:2d}  t={event.release_time:6.2f}s  "
                      f"{'MADE  ' if outcome.made else 'MISSED'} p={outcome.probability:.3f}  "
                      f"resolved t={outcome.resolution_time:.2f}s  edge={outcome.edge_strength:.2f}"
                      + ("" if outcome.timing_reliable else "  [timing contaminated]"),
                      flush=True)
            made = sum(1 for o in outcomes.values() if o.made)
            print(f"    {made} made / {len(outcomes) - made} missed", flush=True)

    curve = probability_curve(windows, len(frames))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({
            "video": str(args.video),
            "frames": len(frames),
            "fps": src_fps,
            "threshold": args.threshold,
            "windows_positive": positive,
            "windows_total": len(windows),
            "possession_spans": [s.to_dict(fps=src_fps) for s in spans],
            "shots": [dict(e.to_dict(),
                           **({"window_release": window_release[e.release_frame]}
                              if e.release_frame in window_release else {}),
                           **({"outcome": outcomes[e.release_frame].to_dict()}
                              if e.release_frame in outcomes else {}))
                      for e in events],
        }, indent=2))
        print(f"    wrote {args.json}", flush=True)

    if args.render:
        print("5/5 rendering", flush=True)
        render(args, frames, ball_track, possessors, filled, events, curve, src_fps, outcomes,
               window_release)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
