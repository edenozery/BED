"""Locate the frame the ball reaches the hoop, per made/missed clip.

This is what makes a *temporally aligned* clip possible. Clips are 60 fps and ~310 frames
long; sampling 32 frames for a model gives 6.2 Hz, so the ball's passage through the rim
plane -- the entire basis for deciding made vs missed -- occupies **2-6 sampled frames**.
A +/-0.5 s window centred on the arrival, sampled at the same 32 frames, is 32 Hz and
gives that event 10-32 frames at no extra compute.

Reuses `bed.shot_classification.localize.find_rim_arrivals` unchanged. Inputs come
entirely from caches, so this decodes no video:

* ball track  -- `data/processed/tracks/shot/<stem>.jsonl`, sampled at `frame_stride=2`,
  so track frame `i` corresponds to **source frame 2i** and the effective rate is 30 fps.
* rim track   -- `bed.data_prep.rim_boxes`, one entry per source frame.

Arrivals are searched in track-frame units and reported in **source** frames.

Every clip gets an answer, but not all answers are equal, so each carries a `source` tag:

* ``rim_arrival``  -- `find_rim_arrivals` fired. Trustworthy.
* ``min_distance`` -- no arrival cleared the distance threshold; the frame of closest
  ball-rim approach is used instead. Usually a shot the ball detector lost near the hoop.
* ``clip_centre``  -- no usable ball track at all. A guess; filter these out rather than
  treating them as aligned.

`localize`'s thresholds were tuned by eye on one broadcast video and CLAUDE.md records
that none of it is numerically validated, which is why the tag exists and why coverage is
reported rather than assumed.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from bed.common.detections import Detection, read_jsonl
from bed.data_prep.rim_boxes import RimTrack, load_rim_track

#: Tracks were built with this stride, so source_frame = track_frame * TRACK_STRIDE.
TRACK_STRIDE = 2
#: Effective frame rate of the track sequence (60 fps source / stride).
TRACK_FPS = 30.0
SOURCE_FPS = 60.0
FRAME_HEIGHT = 720


@dataclass
class ClipArrival:
    stem: str
    class_dir: str
    arrival_frame: int      # source-frame index
    source: str
    rim_distance: float
    rim_xy: List[float]
    num_arrivals: int
    rim_unstable: bool
    ball_coverage: float

    def to_dict(self) -> dict:
        return asdict(self)


def _ball_track_by_frame(path: Path, length: int) -> List[Optional[Detection]]:
    track: List[Optional[Detection]] = [None] * length
    for det in read_jsonl(path):
        if 0 <= det.frame < length:
            track[det.frame] = det
    return track


def arrival_for_clip(
    stem: str,
    class_dir: str,
    track_path: Path,
    rim: RimTrack,
    max_rim_distance_px: float = 150.0,
) -> ClipArrival:
    """Find the rim-arrival frame for one clip. Never fails; degrades via `source`."""
    from bed.shot_classification.localize import find_rim_arrivals

    num_source = len(rim.centres)
    num_track = max(1, num_source // TRACK_STRIDE)
    ball = _ball_track_by_frame(track_path, num_track) if track_path.exists() else [None] * num_track
    coverage = sum(1 for b in ball if b is not None) / max(len(ball), 1)

    # rim positions keyed by *track* frame, so both sequences share an index space
    rim_by_track = {i: rim.at(i * TRACK_STRIDE) for i in range(num_track)}

    arrivals = find_rim_arrivals(
        ball, rim_by_track, FRAME_HEIGHT, TRACK_FPS,
        max_rim_distance_px=max_rim_distance_px,
    )

    def distance_at(track_frame: int) -> float:
        det = ball[track_frame] if 0 <= track_frame < len(ball) else None
        if det is None:
            return float("inf")
        rx, ry = rim_by_track[track_frame]
        return float(np.hypot(det.center[0] - rx, det.center[1] - ry))

    if arrivals:
        # the closest approach among detected arrivals is the shot that resolved at the rim
        best = min(arrivals, key=distance_at)
        chosen, tag = best, "rim_arrival"
    else:
        candidates = [i for i, b in enumerate(ball) if b is not None]
        if candidates:
            chosen = min(candidates, key=distance_at)
            tag = "min_distance"
        else:
            chosen, tag = num_track // 2, "clip_centre"

    return ClipArrival(
        stem=stem,
        class_dir=class_dir,
        arrival_frame=int(chosen * TRACK_STRIDE),
        source=tag,
        rim_distance=round(distance_at(chosen), 1) if np.isfinite(distance_at(chosen)) else -1.0,
        rim_xy=[round(v, 1) for v in rim.at(chosen * TRACK_STRIDE)],
        num_arrivals=len(arrivals),
        rim_unstable=rim.unstable,
        ball_coverage=round(coverage, 3),
    )


def build_arrivals(
    clips_root: Path,
    tracks_root: Path,
    boxes_root: Path,
    output: Path,
    class_dirs=(("shot_made", 1), ("shot_missed", 0)),
    max_rim_distance_px: float = 150.0,
    limit: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, dict]:
    """Compute arrivals for every clip and write them to a single JSON."""
    results: Dict[str, dict] = {}
    for class_dir, _label in class_dirs:
        source_dir = Path(clips_root) / class_dir
        if not source_dir.exists():
            continue
        clips = sorted(p for p in source_dir.iterdir() if p.suffix.lower() == ".mp4")
        if limit:
            clips = clips[:limit]
        for n, clip in enumerate(clips, 1):
            rim = load_rim_track(boxes_root, class_dir, clip.stem)
            if rim is None:
                continue
            arrival = arrival_for_clip(
                clip.stem, class_dir,
                Path(tracks_root) / f"{clip.stem}.jsonl",
                rim, max_rim_distance_px=max_rim_distance_px,
            )
            results[f"{class_dir}/{clip.stem}"] = arrival.to_dict()
            if verbose and n % 250 == 0:
                print(f"    {class_dir}: {n}/{len(clips)}", flush=True)

    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(results, indent=1))
    return results


def summarize(results: Dict[str, dict]) -> str:
    """Coverage report -- the number that decides whether the aligned arm is usable."""
    if not results:
        return "no clips"
    total = len(results)
    by_source: Dict[str, int] = {}
    for row in results.values():
        by_source[row["source"]] = by_source.get(row["source"], 0) + 1
    unstable = sum(1 for r in results.values() if r["rim_unstable"])
    coverage = np.array([r["ball_coverage"] for r in results.values()])
    confident = by_source.get("rim_arrival", 0) / total

    lines = [f"{total} clips"]
    for tag in ("rim_arrival", "min_distance", "clip_centre"):
        if tag in by_source:
            lines.append(f"  {tag:<13} {by_source[tag]:5d}  ({by_source[tag] / total:.1%})")
    lines.append(f"  rim unstable  {unstable:5d}  ({unstable / total:.1%})")
    lines.append(f"  ball coverage p10 {np.percentile(coverage, 10):.2f} "
                 f"median {np.median(coverage):.2f} p90 {np.percentile(coverage, 90):.2f}")
    lines.append(f"  confident alignment: {confident:.1%}"
                 + ("" if confident >= 0.70 else "   << below 70%: analyse on the confident subset only"))
    return "\n".join(lines)
