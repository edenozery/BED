"""Bridge detector gaps by propagating SAM2/SAMURAI from the last good detection.

A drop-in alternative to `bed.tracking.interpolation.interpolate_gaps`: same call
shape, same return type, so the two are directly comparable in
`scripts/eval_ball_tracking.py`.

Why it exists, measured on 43 hand-labeled frames where the ball is visible but the
detector found nothing:

    SAMURAI        median error 12.3px   81.4% within tolerance
    interpolation  median error 17.9px   58.1% within tolerance

Linear interpolation draws a straight line between the detections either side of a
gap; a ball in flight follows an arc, so the line cuts the corner. SAMURAI follows
the actual pixels.

**What this does NOT fix.** It was originally proposed on the theory that SAMURAI
could report "object lost" where interpolation always invents a position, which
would have addressed the false-positive rate of 1.000 on genuinely-absent frames.
That theory was tested and is false: across 23 frames where the ball is truly gone,
SAMURAI reported a box every single time, latching onto something else rather than
going quiet. Mask size doesn't separate the two cases either (median 31px when
genuinely tracking vs 37px when hallucinating, with overlapping ranges), and neither
does gap length (real gaps 19/6/4/4/4/3/3 frames vs absent runs 9/2/3/9 -- they
overlap). So this improves *where* the ball is placed during a gap, not *whether* one
should be placed at all. That remains an open problem.

Cost: roughly 1s for a short gap and 8s for a 19-frame one, including per-gap
predictor setup. It only runs inside gaps, so on typical footage that is a small
fraction of frames.
"""
from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from bed.common.detections import Detection
from bed.tracking.interpolation import interpolate_gaps

logger = logging.getLogger(__name__)

Bbox = Tuple[float, float, float, float]


def _find_gaps(resolved: Sequence[Optional[Detection]], max_gap: int) -> List[Tuple[int, int, int]]:
    """Locate fillable gaps as (seed_frame, gap_start, gap_end).

    Only gaps bracketed by real detections are returned -- a leading or trailing run
    of `None` has nothing to seed from, exactly as `interpolate_gaps` refuses to
    extrapolate past the ends.
    """
    known = [i for i, d in enumerate(resolved) if d is not None]
    gaps = []
    for left, right in zip(known, known[1:]):
        length = right - left - 1
        if 0 < length <= max_gap:
            gaps.append((left, left + 1, right - 1))
    return gaps


def bridge_gaps_with_samurai(
    resolved: Sequence[Optional[Detection]],
    video_path: str,
    max_gap: int = 15,
    min_samurai_gap: int = 8,
    tracker=None,
    fall_back_to_interpolation: bool = True,
) -> List[Optional[Detection]]:
    """Fill gaps in a resolved trajectory by propagating SAMURAI through them.

    Args:
        resolved: per-frame detections from a `BallTracker`, `None` where unresolved.
        video_path: the .mp4 those frames came from -- SAMURAI needs pixels, which is
            why this is a post-processing step rather than a `BallTracker`.
        max_gap: longest gap to bridge. Longer runs are left as `None`, on the same
            reasoning as `interpolate_gaps`: they usually mean the ball genuinely
            left the scene, and bridging invents motion that never happened.
        min_samurai_gap: gaps shorter than this are interpolated instead, because
            SAMURAI does not measurably beat a straight line over them and costs
            ~0.8s of setup each. On the labeled clip the two tied for gaps <= 15 and
            SAMURAI only pulled ahead on a 19-frame gap; on the training clips 61%
            of gaps are a single frame and 84% are <= 3, so this removes almost all
            of the cost while keeping the cases where the ball's arc actually
            diverges from a chord.
        tracker: an existing `SamuraiTracker` to reuse across calls; built on demand
            otherwise. Reuse matters -- checkpoint loading dominates short gaps.
        fall_back_to_interpolation: if SAMURAI fails on a gap (import error, decode
            failure, empty result), fill it linearly instead of leaving a hole.
            Keeps this strictly no-worse than the interpolation baseline.

    Returns:
        A new list of the same length. Bridged frames carry the SAMURAI box and the
        confidence of the detection that seeded them.
    """
    out = list(resolved)
    all_gaps = _find_gaps(out, max_gap)
    gaps = [g for g in all_gaps if (g[2] - g[1] + 1) >= min_samurai_gap]

    # short gaps go to interpolation, which is as accurate here and far cheaper
    if len(gaps) < len(all_gaps):
        out = interpolate_gaps(out, max_gap=min(min_samurai_gap - 1, max_gap))

    if not gaps:
        return out

    if tracker is None:
        try:
            from bed.possession.samurai_backend import SamuraiTracker

            tracker = SamuraiTracker()
        except Exception as exc:  # noqa: BLE001 - optional heavy dependency
            logger.warning("SAMURAI unavailable (%s); %s", exc,
                           "falling back to interpolation" if fall_back_to_interpolation else "leaving gaps")
            return interpolate_gaps(resolved, max_gap=max_gap) if fall_back_to_interpolation else out

    import cv2

    for seed_idx, gap_start, gap_end in gaps:
        seed = out[seed_idx]
        try:
            boxes = _track_gap(tracker, video_path, seed, seed_idx, gap_end, cv2)
        except Exception as exc:  # noqa: BLE001 - one bad gap must not kill the pass
            logger.warning("SAMURAI failed on gap %d-%d: %s", gap_start, gap_end, exc)
            boxes = {}

        filled = 0
        for frame_idx in range(gap_start, gap_end + 1):
            box = boxes.get(frame_idx - seed_idx)
            if box is None:
                continue
            out[frame_idx] = Detection(
                frame=frame_idx, cls=seed.cls,
                x1=box[0], y1=box[1], x2=box[2], y2=box[3],
                conf=seed.conf,
            )
            filled += 1

        if filled == 0 and fall_back_to_interpolation:
            # bridge just this gap linearly, leaving the rest of the trajectory alone
            window = out[seed_idx : gap_end + 2]
            for offset, det in enumerate(interpolate_gaps(window, max_gap=max_gap)):
                if out[seed_idx + offset] is None:
                    out[seed_idx + offset] = det

    return out


def _track_gap(tracker, video_path: str, seed: Detection, seed_idx: int, gap_end: int, cv2) -> dict:
    """Propagate from `seed_idx` to `gap_end`, returning {offset_from_seed: bbox}.

    SAM2 reads a video file, so the gap is written out as a short temporary clip
    rather than handing it the whole source video -- `init_state` would otherwise
    decode every frame up to the gap for each gap.
    """
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise IOError(f"could not open {video_path}")

    frames = []
    idx = 0
    while True:
        ok, frame = capture.read()
        if not ok or idx > gap_end:
            break
        if idx >= seed_idx:
            frames.append(frame)
        idx += 1
    capture.release()

    if len(frames) < 2:
        return {}

    temp_dir = Path(tempfile.mkdtemp())
    clip_path = temp_dir / "gap.mp4"
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, height))
    for frame in frames:
        writer.write(frame)
    writer.release()

    return tracker.track(
        str(clip_path), init_bbox=seed.bbox, init_frame_idx=0, max_frames=len(frames) + 1
    )
