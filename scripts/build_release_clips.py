#!/usr/bin/env python3
"""Build a dataset for learning the SHOOTER'S MOTION rather than the ball at the rim.

    python3 scripts/build_release_clips.py --limit 10

Why this dataset exists. The deployed shot classifier decides from the ball arriving at
the hoop, not from the shooting action -- established three independent ways: masking all
but a 2 s span costs almost no accuracy (AUC 0.990 vs 0.992), occlusion attribution peaks
0.74 s from the geometric rim arrival against 1.61 s from the release, and scanning the
masked template across a whole video puts its peaks at the rim. A model trained on whole
5 s clips has no reason to do otherwise: the rim event is the easiest available cue.

This builds clips where that cue is largely unavailable and the shooting motion is not:

* **shot**: 1.5 s with the release in the **middle** (0.75 s), so the clip covers the
  gather and leap before it and the first 0.75 s of flight after.
* **no_shot**: a random 1.5 s window, same treatment otherwise.

The tail after the release must stay shorter than the ball's flight, or the rim arrival
lands inside the clip and hands back the very cue this dataset removes. `--min-flight-sec`
enforces that and defaults just above the tail.

Release times come from the kinematic estimator (rim arrival, then backtracking along the
ball's flight), and only clips whose timing is *trustworthy* are kept -- see
`is_confident`. A mistimed release would put the wrong moment at 1.5 s and teach the model
the wrong thing, so the filter is deliberately strict and its rejections are reported.

**The crop tracks the ball**, so the ball is centred in every frame. Frames with no
detection hold the last known centre, matching how `bed.data_prep.crop_clips` renders the
other clip datasets -- which also keeps this dataset consistent with them.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

SOURCE_FPS = 60.0
TRACK_STRIDE = 2          # tracks were built at every 2nd source frame
OUT_FPS = 30.0
CROP_PX = 560             # matches the crop the other clip datasets use
OUT_PX = 224
#: Fraction of the crop height to drop the centre below the ball. 0.0 = centre on the ball.
#: A downward offset frames the shooter's body rather than the release point, which helps
#: on high releases, but it also decouples the crop from the ball and was not wanted here.
#: Exposed as --centre-drop so it can be revisited without editing code.
CENTRE_DROP_FRAC = 0.0


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips-root", type=Path, default=Path("datasets/shot_vs_noshot_clips"))
    ap.add_argument("--tracks-root", type=Path, default=Path("data/processed/tracks"))
    ap.add_argument("--arrivals", type=Path, default=Path("data/processed/rim_arrivals.json"))
    ap.add_argument("--out", type=Path, default=Path("data/processed/release_clips"))
    ap.add_argument("--limit", type=int, default=10, help="Clips per class")
    ap.add_argument("--clip-sec", type=float, default=1.5)
    ap.add_argument("--release-at-sec", type=float, default=0.75,
                    help="Where the release sits inside the clip (default: the middle)")
    ap.add_argument("--min-coverage", type=float, default=0.85)
    ap.add_argument("--min-flight-sec", type=float, default=0.8,
                    help="Must exceed the clip's tail after the release, or the ball "
                         "reaches the rim INSIDE the clip and the rim cue this dataset "
                         "exists to remove comes back. Default 0.8 > the 0.75s tail.")
    ap.add_argument("--max-flight-sec", type=float, default=1.8,
                    help="Reject longer flights. backtrack_release clamps at 2.0s, "
                         "so a result at/near the cap means it never found a release "
                         "and just walked back to the limit. A real jump shot is "
                         "0.8-1.5s of flight anyway.")
    ap.add_argument("--crop-px", type=int, default=CROP_PX)
    ap.add_argument("--centre-drop", type=float, default=CENTRE_DROP_FRAC,
                    help="Drop the crop centre this fraction of the crop below the ball. "
                         "0.0 centres on the ball.")
    ap.add_argument("--allow-scene-cuts", action="store_true",
                    help="Keep windows containing a camera change (filtered by default)")
    ap.add_argument("--no-shot-limit", type=int, default=None,
                    help="Defaults to the number of shot clips kept, for a balanced set")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sheets", type=Path, default=Path("outputs/release_clip_sheets"))
    return ap.parse_args()


def load_track(path: Path, num_source_frames: int):
    """Ball centre per SOURCE frame index (tracks are stored at every 2nd frame)."""
    from bed.common.detections import read_jsonl

    centres = {}
    if path.exists():
        for det in read_jsonl(path):
            centres[det.frame * TRACK_STRIDE] = det.center
    return centres


def is_confident(info: dict, release: Optional[int], arrival: int, num_frames: int,
                 args) -> Optional[str]:
    """Reason to reject this clip, or None to keep it.

    Strict on purpose: a mistimed release puts the wrong moment at the 1.5 s mark and
    teaches the model to fire on whatever is actually there.
    """
    if info.get("source") != "rim_arrival":
        return "arrival not confident"
    if info.get("rim_unstable"):
        return "rim track unstable"
    if info.get("ball_coverage", 0.0) < args.min_coverage:
        return f"ball coverage {info.get('ball_coverage', 0):.2f}"
    if release is None:
        return "backtrack failed"
    flight = (arrival - release) / SOURCE_FPS
    if not (args.min_flight_sec <= flight <= args.max_flight_sec):
        return f"implausible flight {flight:.2f}s"
    if release - args.release_at_sec * SOURCE_FPS < 0:
        return "not enough footage before the release"
    tail = args.clip_sec - args.release_at_sec
    if release + tail * SOURCE_FPS > num_frames:
        return "not enough footage after the release"
    return None


def shooter_centre(ball_centre, crop_px: int, drop_frac: float):
    """Crop centre: the ball, optionally dropped to frame the shooter's body instead."""
    return (ball_centre[0], ball_centre[1] + drop_frac * crop_px)


def render_window(frames, start: int, count: int, track, stride: int, out_path: Path,
                  crop_px: int = CROP_PX, drop_frac: float = 0.0,
                  fallback=None) -> bool:
    """Render the window with the crop CENTRED ON THE BALL IN EVERY FRAME.

    `track` maps source-frame index -> ball centre. Frames with no detection hold the last
    known centre, the same fallback `bed.data_prep.crop_clips` uses, so a detection gap
    freezes the framing rather than snapping it to the frame centre.
    """
    from bed.data_prep.crop_clips import crop_around

    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), OUT_FPS,
                             (OUT_PX, OUT_PX))
    written = 0
    last = fallback
    # Tracks exist only on every TRACK_STRIDE-th SOURCE frame, so a window whose start has
    # the wrong parity would never hit a key and the crop would silently freeze at the
    # fallback -- measured 0/45 hits before this snap was added. Snap the lookup to the
    # nearest stored frame instead of requiring an exact match.
    keys = sorted(track)
    try:
        for i in range(start, min(start + count, len(frames)), stride):
            if keys:
                nearest = min(keys, key=lambda k: abs(k - i))
                if abs(nearest - i) <= stride:
                    last = track[nearest]
            centre = last if last is not None else (frames[i].shape[1] / 2,
                                                    frames[i].shape[0] / 2)
            writer.write(crop_around(frames[i], shooter_centre(centre, crop_px, drop_frac),
                                     crop_px, OUT_PX))
            written += 1
    finally:
        writer.release()
    if written < 4:
        out_path.unlink(missing_ok=True)
        return False
    return True


def has_scene_cut(frames, start: int, count: int, stride: int, threshold: float = 0.35) -> bool:
    """True if a camera change falls inside the window.

    Applied to BOTH classes on purpose. A random no_shot window straddles a broadcast cut
    far more often than a shot window tightly placed around a release, and if cuts end up
    commoner in one class the model can learn "cut => no shot" instead of the shooting
    motion -- the same shape of shortcut as the clip-ID confound in the made/missed set.
    Filtering symmetrically removes it as a cue rather than trading one imbalance for
    another.
    """
    previous = None
    for i in range(start, min(start + count, len(frames)), stride):
        small = cv2.cvtColor(cv2.resize(frames[i], (160, 90)), cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([small], [0, 1], None, [32, 32], [0, 180, 0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        if previous is not None and 1.0 - cv2.compareHist(previous, hist, cv2.HISTCMP_CORREL) > threshold:
            return True
        previous = hist
    return False


def read_frames(path: Path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def main() -> int:
    from bed.data_prep.rim_boxes import load_rim_track
    from bed.shot_classification.localize import backtrack_release, ball_vertical_series

    args = parse_args()
    arrivals = {k.split("/")[1]: (k.split("/")[0], v)
                for k, v in json.loads(args.arrivals.read_text()).items()}
    for name in ("shot", "no_shot"):
        (args.out / name).mkdir(parents=True, exist_ok=True)
    args.sheets.mkdir(parents=True, exist_ok=True)

    rows = ["class_dir,clip,label"]
    meta, rejected = [], {}
    random.seed(args.seed)

    # ---- shot clips: release placed at `release_at_sec` -----------------------------
    stems = sorted(arrivals)
    random.shuffle(stems)
    kept = 0
    for stem in stems:
        if kept >= args.limit:
            break
        class_dir, info = arrivals[stem]
        source = args.clips_root / class_dir / f"{stem}.mp4"
        if not source.exists():
            continue

        rim = load_rim_track("shot_detection_cache_basket/boxes", class_dir, stem)
        if rim is None:
            rejected["no rim track"] = rejected.get("no rim track", 0) + 1
            continue
        num_frames = len(rim.centres)
        track = load_track(args.tracks_root / "shot" / f"{stem}.jsonl", num_frames)

        # backtrack in TRACK-frame space (30 fps), then convert back to source frames
        num_track = max(1, num_frames // TRACK_STRIDE)
        detections = [None] * num_track
        from bed.common.detections import Detection
        for src_frame, (cx, cy) in track.items():
            j = src_frame // TRACK_STRIDE
            if 0 <= j < num_track:
                detections[j] = Detection(frame=j, cls=0, x1=cx - 10, y1=cy - 10,
                                          x2=cx + 10, y2=cy + 10, conf=0.9)
        cy_series, _ = ball_vertical_series(detections)
        arrival_track = int(info["arrival_frame"] // TRACK_STRIDE)
        release_track = backtrack_release(cy_series, arrival_track, SOURCE_FPS / TRACK_STRIDE)
        release = int(release_track * TRACK_STRIDE) if release_track is not None else None

        reason = is_confident(info, release, info["arrival_frame"], num_frames, args)
        if reason:
            rejected[reason] = rejected.get(reason, 0) + 1
            continue

        centre = track.get(release) or track.get(min(track, key=lambda f: abs(f - release))
                                                 if track else None)
        if centre is None:
            rejected["no ball at release"] = rejected.get("no ball at release", 0) + 1
            continue

        frames = read_frames(source)
        if not frames:
            continue
        start = int(release - args.release_at_sec * SOURCE_FPS)
        count = int(args.clip_sec * SOURCE_FPS)
        if not args.allow_scene_cuts and has_scene_cut(frames, start, count, TRACK_STRIDE):
            rejected["scene cut in window"] = rejected.get("scene cut in window", 0) + 1
            continue
        out_path = args.out / "shot" / f"{stem}.mp4"
        if not render_window(frames, start, count, track, TRACK_STRIDE, out_path,
                             args.crop_px, args.centre_drop, fallback=centre):
            rejected["render failed"] = rejected.get("render failed", 0) + 1
            continue

        rows.append(f"shot,{stem},1")
        meta.append({"clip": stem, "label": 1, "source_class": class_dir,
                     "release_source_frame": release,
                     "release_in_clip_sec": args.release_at_sec,
                     "arrival_source_frame": info["arrival_frame"],
                     "flight_sec": round((info["arrival_frame"] - release) / SOURCE_FPS, 3),
                     "ball_coverage": info.get("ball_coverage")})
        kept += 1
        print(f"  shot  {stem}: release @{release / SOURCE_FPS:.2f}s, "
              f"flight {(info['arrival_frame'] - release) / SOURCE_FPS:.2f}s", flush=True)

    # ---- no_shot clips: ID-MATCHED to the shot clips --------------------------------
    # Sampling no_shot at random gives it a different clip-ID distribution from shot
    # (measured: no_shot reached ID 13763 while shot stops at 6854, so half the no_shot
    # clips were label-determined by ID alone and a single-threshold oracle scored 0.749
    # against a 0.500 baseline). Clip ID tracks the source game, so that is visible in the
    # pixels -- the same defect that invalidated the prototype's made/missed numbers.
    # Matching each shot clip to the nearest-ID no_shot clip removes it.
    import re as _re

    def clip_id(name):
        m = _re.match(r"^(\d+)", name)
        return int(m.group(1)) if m else -1

    kept_ids = sorted(clip_id(m["clip"]) for m in meta if m["label"] == 1)
    available = sorted(((clip_id(f.stem), f) for f in (args.clips_root / "no_shot").glob("*.mp4")
                        if clip_id(f.stem) >= 0), key=lambda t: t[0])
    no_shot_files = []
    used = set()
    for target in kept_ids:
        best = None
        for i, (cid, path) in enumerate(available):
            if i in used:
                continue
            if best is None or abs(cid - target) < abs(available[best][0] - target):
                best = i
        if best is not None:
            used.add(best)
            no_shot_files.append(available[best][1])
    # a few extra in reserve, since scene-cut rejection will drop some
    no_shot_files += [p for i, (_c, p) in enumerate(available) if i not in used]
    target = args.no_shot_limit if args.no_shot_limit is not None else kept
    made, cut_rejects = 0, 0
    for source in no_shot_files:
        if made >= target:
            break
        frames = read_frames(source)
        count = int(args.clip_sec * SOURCE_FPS)
        if len(frames) < count + 2:
            continue
        start = random.randint(0, len(frames) - count - 1)
        if not args.allow_scene_cuts and has_scene_cut(frames, start, count, TRACK_STRIDE):
            cut_rejects += 1
            continue
        track = load_track(args.tracks_root / "no_shot" / f"{source.stem}.jsonl", len(frames))
        mid = start + count // 2
        centre = (track.get(min(track, key=lambda f: abs(f - mid)))
                  if track else (frames[0].shape[1] / 2, frames[0].shape[0] / 2))
        out_path = args.out / "no_shot" / f"{source.stem}.mp4"
        if not render_window(frames, start, count, track, TRACK_STRIDE, out_path,
                             args.crop_px, args.centre_drop, fallback=centre):
            continue
        rows.append(f"no_shot,{source.stem},0")
        meta.append({"clip": source.stem, "label": 0, "window_start_sec": start / SOURCE_FPS})
        made += 1
        print(f"  no_shot {source.stem}: window @{start / SOURCE_FPS:.2f}s", flush=True)

    (args.out / "labels.csv").write_text("\n".join(rows) + "\n")
    (args.out / "manifest.json").write_text(json.dumps({
        "stage": "release_clips", "clip_sec": args.clip_sec,
        "release_at_sec": args.release_at_sec,  "out_px": OUT_PX,
        "fps": OUT_FPS, "crop": "tracks the ball; ball centred in every frame",
        "crop_px": args.crop_px,
        "centre_drop_frac": CENTRE_DROP_FRAC,
        "shot": kept, "no_shot": made,
    }, indent=1))
    (args.out / "clips.json").write_text(json.dumps(meta, indent=1))

    print(f"\nwrote {kept} shot / {made} no_shot to {args.out}")
    if cut_rejects:
        print(f"no_shot windows rejected for a scene cut: {cut_rejects}")
    if rejected:
        print("rejected shot clips (timing not trustworthy):")
        for reason, n in sorted(rejected.items(), key=lambda kv: -kv[1]):
            print(f"    {n:4d}  {reason}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
