#!/usr/bin/env python3
"""Detect and time shot releases from the release model, respecting scene cuts.

    PYTORCH_ENABLE_MPS_FALLBACK=1 python3 scripts/release_detect.py --render out.mp4

Ground truth: releases hand-labelled on finals2025.mp4 at frames 70, 458, 806, 1123,
1454, 1691, 1868, and -- the set that actually matters -- 50 hand-labelled clips in
`data/ground_truth/shot_release_frames.json`.

The design, in order:

1. **Split the video at scene cuts and require every window to lie entirely inside one
   segment.** A window straddling a cut shows two unrelated scenes, so the model's output
   on it is meaningless. Use `bed.common.scene_cuts`, which fuses histogram with SSIM --
   a histogram alone fires on camera flashes, and flashes correlate with releases because
   photographers shoot when a player does.
2. **Slide the release model** (1.5 s ball-centred windows, trained with the release at
   the window centre) and take runs of `--min-consecutive` STRICTLY consecutive windows
   above `--threshold`. Bridging sub-threshold dips chains isolated spikes into fake runs
   and was the source of every false positive.
3. **Place the release inside the run** per `--placement` (default `middle`).

No rim, no kinematics: detection and timing both come from the curve. The only remaining
dependency is the ball track, which the model needs for its crops.

An earlier version had an "at-cut" special case built on the claim that 4 of 7 releases sat
within 5 frames of a cut. That claim was wrong -- those were camera flashes, not cuts. With
correct cuts every labelled release is mid-segment and the branch never fires.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

CACHE = Path("outputs/cache/finals2025_0-2013_c0.1")
TRUE_RELEASES = [70, 458, 806, 1123, 1454, 1691, 1868]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, default=Path("videos/finals2025.mp4"))
    ap.add_argument("--checkpoint", type=Path, default=Path("outputs/release_model/s0/best_model.pt"))
    ap.add_argument("--window-sec", type=float, default=1.5)
    ap.add_argument("--stride-sec", type=float, default=0.1)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--halfmax-frac", type=float, default=0.4,
                    help="Fraction of a run's own peak height whose rising crossing marks "
                         "the release, for --placement halfmax. Insensitive: 0.3-0.6 all "
                         "score 72-80%% within +/-5 frames on the 25 random labelled clips.")
    ap.add_argument("--placement", type=str, default="middle",
                    choices=["middle", "halfmax", "edge"],
                    help="Where in a run the release sits. 'middle' is the midpoint of the "
                         "run, 'halfmax' the rising crossing of half the run's own peak "
                         "height plus half a window, 'edge' run_start + half_window. "
                         "DEFAULT IS 'middle' BY THE OWNER'S CHOICE, not by the numbers: on "
                         "the 25 randomly chosen hand-labelled clips halfmax lands within "
                         "+/-5 frames on 80%% of them (median 2 frames) against 56%% for "
                         "middle and 7%% for edge. Middle was preferred after inspecting "
                         "outputs/release_placement_compare.mp4, where the two agree on 4 of "
                         "7 finals2025 shots and middle is 0.9 frames better on the rest. "
                         "Do not silently flip this back to halfmax -- see CLAUDE.md.")
    ap.add_argument("--max-dips", type=int, default=0,
                    help="Sub-threshold windows tolerated inside a run. 0 by default: "
                         "allowing one adds a false positive (1017) and worsens timing "
                         "2.4 -> 3.0 frames without recovering anything, because the "
                         "midpoint already averages away the curve's jumpiness.")
    ap.add_argument("--smooth-k", type=int, default=0,
                    help="Moving-average width over the curve before thresholding. OFF by "
                         "default: it helps the 'edge' placement (2.7 -> 2.1 frames) but "
                         "HURTS 'middle' (2.4 -> 3.3), since a midpoint already averages "
                         "the whole run and smoothing only blurs its endpoints.")
    ap.add_argument("--edge-tol-sec", type=float, default=0.9,
                    help="A peak this close to a segment's first valid window means the "
                         "release happened at the cut, before any window could centre on it")
    ap.add_argument("--min-separation-sec", type=float, default=2.0)
    ap.add_argument("--rim-gate-px", type=float, default=0.0,
                    help="Require the ball within this many px of the rim inside "
                         "--rim-lookahead of the detected release. DISABLED by default: "
                         "detection and timing are meant to come from the release model "
                         "alone, without any rim dependency.")
    ap.add_argument("--rim-lookahead-sec", type=float, default=2.5)
    ap.add_argument("--min-consecutive", type=int, default=5,
                    help="Windows that must be consecutively above threshold for a "
                         "mid-segment run. At-cut runs are exempt: they are clipped by the "
                         "segment boundary and are only 1-2 windows wide by construction. "
                         "This barely matters: on the 50 labelled clips recall is FLAT from "
                         "5 to 12, so do not spend time tuning it. The value looked "
                         "load-bearing on finals2025 alone (false positive 1034 runs 5, "
                         "borderline shot 1264 runs 6) -- that was 8 labels on one clip.")
    ap.add_argument("--tolerance-frames", type=int, default=30, help="Scoring tolerance")
    ap.add_argument("--end", type=int, default=2013)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--render", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("outputs/release_detect.json"))
    return ap.parse_args()


def _smooth_curve(values, k: int):
    """Moving average over the probability curve, edge-padded so length is preserved."""
    if k and k > 1:
        a = np.asarray(values, dtype=float)
        pad = np.pad(a, (k // 2, k // 2), mode="edge")
        return np.convolve(pad, np.ones(k) / k, mode="valid")[:len(a)]
    return np.asarray(values, dtype=float)


def main() -> int:
    from bed.common.config import resolve_device
    from bed.common.detections import read_jsonl
    from bed.common.video_io import VideoReader
    from bed.data_prep.crop_clips import crop_around
    from bed.data_prep.rim_centric import IMAGENET_MEAN, IMAGENET_STD
    from bed.training.train_video_clip import build_model

    args = parse_args()
    frames = []
    with VideoReader(args.video) as reader:
        fps = reader.fps
        for i, f in enumerate(reader.frames()):
            if i >= args.end:
                break
            frames.append(f)
    track = {}
    for det in read_jsonl(CACHE / "ball_track.jsonl"):
        if 0 <= det.frame < len(frames):
            track[det.frame] = det.center
    keys = sorted(track)
    cuts = sorted(json.loads((CACHE / "scene_cuts.json").read_text()))
    bounds = [0] + cuts + [len(frames)]
    segments = [(a, b) for a, b in zip(bounds, bounds[1:]) if b > a]

    device = torch.device(resolve_device(None))
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ck.get("config", {}) or {}
    num_frames, resize = cfg.get("num_frames", 32), cfg.get("resize", 112)
    crop_px = int(round(560 * frames[0].shape[0] / 720))
    model = build_model("slowfast", num_frames=num_frames, num_classes=2)
    model.load_state_dict(ck["model_state_dict"])
    model.to(device).eval()

    span = int(args.window_sec * fps)
    half = span // 2
    stride = max(1, int(args.stride_sec * fps))

    def build(centre):
        idx = [int(np.clip(round(v), 0, len(frames) - 1))
               for v in np.linspace(centre - half, centre + half - 1, num_frames)]
        last, crops = None, []
        for i in idx:
            if keys:
                n = min(keys, key=lambda k: abs(k - i))
                if abs(n - i) <= 2:
                    last = track[n]
            c = last or (frames[i].shape[1] / 2, frames[i].shape[0] / 2)
            crops.append(crop_around(frames[i], c, crop_px, resize))
        x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float() / 255.0
        return (x[:, [2, 1, 0]] - IMAGENET_MEAN) / IMAGENET_STD

    # windows entirely inside one segment; anything straddling a cut is skipped
    plan = []
    for a, b in segments:
        for c in range(a + half, b - half, stride):
            plan.append((c, a, b))
    print(f"{len(segments)} segments, {len(plan)} cut-respecting windows "
          f"(stride {args.stride_sec}s)", flush=True)

    probs = []
    with torch.no_grad():
        for i in range(0, len(plan), args.batch):
            batch = torch.stack([build(c) for c, _a, _b in plan[i:i + args.batch]]).to(device)
            probs.extend(float(v) for v in torch.softmax(model(batch), dim=1)[:, 1].cpu())
            if (i // args.batch) % 10 == 0:
                print(f"  {min(i + args.batch, len(plan))}/{len(plan)}", flush=True)
    probs = np.array(probs)

    # ---- candidates: the LEADING EDGE of each response run --------------------------
    # The model fires as soon as its window contains post-release footage, i.e. from the
    # window whose END reaches the release. So a run of high probability begins half a
    # window BEFORE the release, and release = run_start + half. Measured offsets of the
    # first >=threshold window on the three mid-segment releases: -21, -20, -26 frames
    # against a half-window of 22.
    #
    # When the release sits at a cut the edge is clipped by the segment boundary: the run
    # begins at the segment's FIRST VALID window, which means the response was already on
    # when the segment started and the release is at or before the cut. Both at-cut and
    # mid-segment cases fall out of the same test.
    by_segment = {}
    for (c, sa, _sb), p in zip(plan, probs):
        by_segment.setdefault(sa, []).append((c, p))
    candidates = []
    # No gap bridging. Bridging sub-threshold dips chained isolated SPIKES into what
    # looked like long runs and produced four false positives (875, 942, 1034, 1753); a
    # real response is strictly consecutive. Measured on the hand labels: consecutive>=3
    # keeps 7/7 releases and removes 3 of the 4 spikes, while smoothing the curve first
    # costs recall (7/7 -> 5/7 at k=3) because it flattens the short at-cut responses.
    min_run = args.min_consecutive

    for a, b in segments:
        sel = by_segment.get(a)
        if not sel:
            # Segment too short for any window. Nothing can be measured here, so nothing
            # is reported. An earlier version proposed the CUT itself as a release, which
            # only ever made sense while the "cuts" were mis-detected camera flashes that
            # happened to coincide with releases; with real cuts no labelled release is at
            # a boundary and the branch produced a false positive at cut 941.
            continue

        cs = [c for c, _p in sel]
        ps_raw = [p for _c, p in sel]
        ps = _smooth_curve(ps_raw, args.smooth_k)
        first_valid = cs[0]

        runs, i = [], 0
        while i < len(ps):
            if ps[i] < args.threshold:
                i += 1
                continue
            j = i
            while j < len(ps) and ps[j] >= args.threshold:
                j += 1
            runs.append((i, j - 1))
            i = j

        for lo, hi in runs:
            if hi - lo + 1 < min_run:
                continue
            peak = max(range(lo, hi + 1), key=lambda k: ps[k])
            if args.placement == "halfmax":
                # Rising crossing of half the run's own height, plus half a window. The
                # offset is the window geometry, not a fitted constant: the model starts
                # responding when its window END reaches the release, so the rise precedes
                # the event by half a window. Sweeping the offset peaks sharply at exactly
                # half_window (80% within +/-5) and collapses either side (24% at +5 frames).
                heights = ps[lo:hi + 1]
                level = args.threshold + args.halfmax_frac * (max(heights) - args.threshold)
                cross = next((k for k in range(lo, hi + 1) if ps[k] >= level), lo)
                frame = cs[cross] + half
            elif args.placement == "middle":
                # midpoint of the run. The response is roughly symmetric about the
                # release -- it begins when the window's end reaches it and ends when the
                # window's start passes it -- so the centre of the run lands on the event
                # and is insensitive to jitter at either endpoint.
                frame = cs[(lo + hi) // 2]
            else:
                frame = cs[lo] + half
            candidates.append({"frame": int(frame), "prob": float(ps[peak]),
                               "at_cut": False, "segment": [a, b],
                               "run": [int(cs[lo]), int(cs[hi])],
                               "run_length": hi - lo + 1,
                               "reason": f"{args.placement} of a {hi - lo + 1}-window run"})

    # ---- rim gate --------------------------------------------------------------------
    # The release model gives detection AND timing on its own, but it fires on some
    # non-shots that look like shots up close (frame 1034: a drive that never becomes a
    # shot, P=0.94, sustained). A real shot's ball reaches the hoop; measured here every
    # true release puts the ball within 50 px of the rim while that one stays 259 px away.
    # This is the one filter that separates them, at the cost of needing the ball track.
    if args.rim_gate_px > 0:
        rim_path = CACHE / "rim_s5.json"
        if rim_path.exists():
            rim = {int(k): v for k, v in json.loads(rim_path.read_text()).items()}
            rim_frames = sorted(rim)
            ball = {det.frame: det.center for det in read_jsonl(CACHE / "ball_track.jsonl")}

            def reaches_rim(release):
                best = float("inf")
                for f in range(release, min(release + int(args.rim_lookahead_sec * fps), len(frames))):
                    if f not in ball:
                        continue
                    nearest = min(rim_frames, key=lambda x: abs(x - f))
                    if abs(nearest - f) > 30:
                        continue
                    best = min(best, float(np.hypot(ball[f][0] - rim[nearest][0],
                                                    ball[f][1] - rim[nearest][1])))
                return best

            before = len(candidates)
            for c in candidates:
                c["rim_distance"] = round(reaches_rim(c["frame"]), 1)
            candidates = [c for c in candidates if c["rim_distance"] <= args.rim_gate_px]
            print(f"rim gate: {before} -> {len(candidates)} candidates "
                  f"(<= {args.rim_gate_px:.0f} px within {args.rim_lookahead_sec}s)", flush=True)

    candidates.sort(key=lambda d: -d["prob"])
    kept = []
    for c in candidates:
        if all(abs(c["frame"] - k["frame"]) >= args.min_separation_sec * fps for k in kept):
            kept.append(c)
    kept.sort(key=lambda d: d["frame"])

    # ---- score against the hand labels ----------------------------------------------
    print(f"\n{'detected':>9}{'prob':>7}{'at cut':>8}   nearest true release")
    for c in kept:
        t = min(TRUE_RELEASES, key=lambda x: abs(x - c["frame"]))
        hit = "HIT" if abs(t - c["frame"]) <= args.tolerance_frames else ""
        print(f"{c['frame']:>9}{c['prob']:>7.2f}{str(c['at_cut']):>8}   "
              f"{t:5d}  (d={c['frame'] - t:+4d} frames = {(c['frame'] - t) / fps:+.2f}s) {hit}")
    found = [t for t in TRUE_RELEASES
             if any(abs(t - c["frame"]) <= args.tolerance_frames for c in kept)]
    errs = [min(abs(t - c["frame"]) for c in kept) for t in found]
    print(f"\nrecall {len(found)}/{len(TRUE_RELEASES)} within "
          f"{args.tolerance_frames} frames ({args.tolerance_frames / fps:.2f}s)")
    print(f"false positives: {len(kept) - len(found)}")
    if errs:
        print(f"timing error on hits: mean {np.mean(errs):.1f} frames "
              f"({np.mean(errs) / fps:.2f}s), max {max(errs)}")
    missed = [t for t in TRUE_RELEASES if t not in found]
    if missed:
        print(f"MISSED: {missed}")

    if args.render:
        render(args, frames, track, keys, kept, cuts, plan, probs, fps)

    args.out.write_text(json.dumps({
        "detections": kept, "true_releases": TRUE_RELEASES,
        "curve": [{"frame": int(c), "prob": round(float(p), 4)}
                  for (c, _a, _b), p in zip(plan, probs)],
        "cuts": cuts, "fps": fps,
    }, indent=1))
    print(f"\nwrote {args.out}")
    return 0


DET = (255, 120, 255)
TRUTH = (0, 255, 255)
CUT = (140, 140, 140)
BALL = (0, 255, 0)


def render(args, frames, track, keys, dets, cuts, plan, probs, fps):
    import cv2

    h, w = frames[0].shape[:2]
    args.render.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.render), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    total = len(frames)
    sy, sh = h - 190, 165
    # the curve has genuine gaps where no window fits inside a segment; do not interpolate
    # across them, since that would invent a response the model never produced
    curve = np.full(total, np.nan)
    for (c, _a, _b), p in zip(plan, probs):
        curve[int(c)] = p
    # Samples sit at window centres, `stride` frames apart, so consecutive FRAME indices
    # are never both populated -- the previous version tested curve[x] and curve[x+1] and
    # therefore drew nothing at all. Join consecutive SAMPLES instead, and only when they
    # are adjacent in the same segment so genuine gaps stay gaps.
    samples = sorted((int(c), float(p)) for (c, _a, _b), p in zip(plan, probs))
    # smoothed curve for display, computed per segment so it never averages across a cut
    smoothed = {}
    if args.smooth_k and args.smooth_k > 1:
        per_seg = {}
        for (c, sa, _sb), p in zip(plan, probs):
            per_seg.setdefault(sa, []).append((int(c), float(p)))
        for sa, items in per_seg.items():
            items.sort()
            sm = _smooth_curve([p for _c, p in items], args.smooth_k)
            smoothed.update({c: float(v) for (c, _p), v in zip(items, sm)})
    smooth_samples = sorted(smoothed.items())
    # join distance from the samples themselves rather than the caller's stride
    gaps = [b - a for (a, _), (b, _) in zip(samples, samples[1:])]
    max_join = max(4, 2 * int(np.median(gaps))) if gaps else 4
    dframes = [d["frame"] for d in dets]
    flash = int(0.6 * fps)

    for i, frame in enumerate(frames):
        c = frame.copy()
        if keys:
            n = min(keys, key=lambda k: abs(k - i))
            if abs(n - i) <= 2:
                cv2.circle(c, (int(track[n][0]), int(track[n][1])), 30, BALL, 3)
        for d in dets:
            if 0 <= i - d["frame"] < flash:
                cv2.rectangle(c, (0, 0), (w - 1, h - 1), DET, 6)
                t = f"RELEASE  frame {d['frame']}  p={d['prob']:.2f}" + ("  [at cut]" if d["at_cut"] else "")
                (tw, th), b = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)
                cv2.rectangle(c, (52, 150 - th - 10), (60 + tw + 8, 150 + b + 10), (0, 0, 0), -1)
                cv2.putText(c, t, (60, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.1, DET, 3)
        for t in TRUE_RELEASES:
            if 0 <= i - t < flash:
                cv2.putText(c, "ground truth", (60, 210), cv2.FONT_HERSHEY_SIMPLEX, 0.9, TRUTH, 2)

        # ---- the curve, which is the ONLY thing detection and timing come from --------
        cv2.rectangle(c, (0, sy - 4), (w, h), (0, 0, 0), -1)
        for frac, lab in ((0.0, "0"), (0.5, "0.5"), (1.0, "1")):
            y = int(sy + sh * (1 - frac))
            cv2.line(c, (34, y), (w, y), (55, 55, 55), 1)
            cv2.putText(c, lab, (6, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
        # scene cuts first, so the curve draws over them
        for cf in cuts:
            x = int(cf * w / total)
            cv2.line(c, (x, sy), (x, h), CUT, 1)
        # threshold
        ty = int(sy + sh * (1 - args.threshold))
        cv2.line(c, (34, ty), (w, ty), (0, 170, 255), 1)
        cv2.putText(c, f"thr {args.threshold}", (w - 92, ty - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 170, 255), 1)
        # the curve itself: gaps are real (no window fits there), never interpolated
        for (f0, p0), (f1, p1) in zip(samples, samples[1:]):
            if f1 - f0 > max_join:
                continue
            above = p0 >= args.threshold and p1 >= args.threshold
            raw_col = (140, 140, 140) if smooth_samples else (235, 235, 235)
            cv2.line(c, (int(f0 * w / total), int(sy + sh * (1 - p0))),
                     (int(f1 * w / total), int(sy + sh * (1 - p1))),
                     (120, 255, 120) if (above and not smooth_samples) else raw_col,
                     3 if (above and not smooth_samples) else 2)
        # smoothed curve on top, in cyan, since that is what the logic reads when enabled
        for (f0, p0), (f1, p1) in zip(smooth_samples, smooth_samples[1:]):
            if f1 - f0 > max_join:
                continue
            above = p0 >= args.threshold and p1 >= args.threshold
            cv2.line(c, (int(f0 * w / total), int(sy + sh * (1 - p0))),
                     (int(f1 * w / total), int(sy + sh * (1 - p1))),
                     (120, 255, 120) if above else (255, 220, 100), 3 if above else 2)
        for t in TRUE_RELEASES:
            cv2.line(c, (int(t * w / total), sy), (int(t * w / total), h), TRUTH, 2)
        for f in dframes:
            x = int(f * w / total)
            cv2.line(c, (x, sy), (x, h), DET, 2)
            cv2.drawMarker(c, (x, sy + 8), DET, cv2.MARKER_TRIANGLE_DOWN, 12, 2)
        cv2.line(c, (int(i * w / total), sy), (int(i * w / total), h), (255, 255, 255), 1)

        cv2.rectangle(c, (0, 0), (w, 60), (0, 0, 0), -1)
        val = "n/a (no window fits)" if np.isnan(curve[i]) else f"{curve[i]:.2f}"
        cv2.putText(c, f"t={i / fps:6.2f}s  frame {i}  P(shot)={val}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        for j, (txt, col) in enumerate([("detected release", DET), ("ground truth", TRUTH),
                                        ("scene cut", CUT),
                                        ("raw P(shot)", (140, 140, 140) if args.smooth_k > 1 else (235, 235, 235)),
                                        ("smoothed (used by the logic)" if args.smooth_k > 1 else "used by the logic", (255, 220, 100) if args.smooth_k > 1 else (235, 235, 235)),
                                        ("above threshold", (120, 255, 120))]):
            cv2.putText(c, txt, (20 + j * 360, h - 200), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
        writer.write(c)
    writer.release()
    print(f"wrote {args.render}")


if __name__ == "__main__":
    raise SystemExit(main())
