"""Locate the *moment of release* of a shot, not just the window containing one.

The window classifiers (`SlowFastShotClassifier.classify_windows` and friends) answer
"does a shot occur somewhere in these 5 seconds". That question cannot resolve a
release frame even in principle: slide a window over a single shot and every window
containing it scores high, so the response is a **plateau roughly as wide as the
window**, not a peak at the release. Taking the argmax of that plateau localises to
within about +/- window_sec/2 -- a couple of seconds, which is useless for "when did
the shooter let go".

So localisation here is a two-stage fusion, and the two stages carry very different
weights:

1. **Coarse (classifier).** The sliding-window probability curve gates *where* to look.
   It contributes a region and a confidence, nothing finer.
2. **Fine (kinematics).** Inside each region the release frame is pinned from the ball
   track and possession spans, which do carry frame-level timing: a shot release is the
   frame where the ball stops being held and begins a sustained ascent toward the rim.

Stage 2 is doing the real work. That is deliberate, and it is also what makes this
robust to the classifier's current failure on continuous footage (it fires on ~93% of
windows of a full game, having been trained on pre-cut clips) -- a saturated gate
degrades this to "find every ball launch", which is still frame-accurate, just
over-triggered.

Nothing here is trained. The kinematic rule is hand-specified physics, so it has no
validation set of its own; `scripts/locate_shots.py --render` exists to check it by eye
against footage until release frames are labelled.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from bed.common.detections import Detection

#: A release must be followed by the ball rising at least this fast, in pixels per
#: second of 1080p-equivalent frame height, sustained over `min_ascent_frames`.
#: Scaled by actual frame height in `find_ascent_onsets`.
DEFAULT_MIN_ASCENT_PX_PER_SEC = 120.0

#: Minimum duration and total gain of a rising run for it to count as a shot launch.
#: Calibrated on finals2025.mp4, where ascent runs are bimodal: median 12 frames /
#: 79 px (dribble bounces) against p90 34 frames / 399 px (real launches). These sit in
#: the valley -- low enough to keep every genuine launch, high enough to drop the
#: dribble mode, taking the raw trigger rate from ~59/min to ~12/min.
DEFAULT_MIN_ASCENT_FRAMES = 12
DEFAULT_MIN_RISE_PX = 150.0

#: A shot ends at the rim. Requiring the ball to arrive within this distance (1080p px)
#: of the detected hoop inside `DEFAULT_RIM_LOOKAHEAD_SEC` is the single most
#: discriminative test available, because a pass or a dribble simply never does it.
#: 150 sits in the middle of an empty valley -- on finals2025.mp4 the launches that do
#: reach the rim get within 50 px, the ones that don't stay beyond 288 px.
DEFAULT_MAX_RIM_DISTANCE_PX = 150.0
DEFAULT_RIM_LOOKAHEAD_SEC = 2.5

#: How far back from a rim arrival the release can possibly be. Covers a long jump
#: shot's flight with margin; longer risks walking back into the preceding dribble.
DEFAULT_MAX_FLIGHT_SEC = 2.0


@dataclass
class ShotEvent:
    """A single shot, timed to the release frame."""

    release_frame: int
    release_time: float
    confidence: float
    #: how the release frame was pinned -- see `locate_shots`
    evidence: str
    window_start_frame: int
    window_end_frame: int
    possessor_bbox: Optional[Tuple[float, float, float, float]] = None
    #: closest the ball came to the rim after this launch, if a rim track was supplied
    rim_distance: Optional[float] = None
    #: False when the launch sits at a scene-cut boundary, i.e. the broadcast cut to a
    #: camera that already shows the ball in flight. The shot is real; the *timing* is
    #: not -- the actual release happened off-camera before the cut.
    timing_reliable: bool = True

    def to_dict(self) -> dict:
        out = {
            "release_frame": self.release_frame,
            "release_time": round(self.release_time, 3),
            "confidence": round(self.confidence, 4),
            "evidence": self.evidence,
            "timing_reliable": self.timing_reliable,
            "window_start_frame": self.window_start_frame,
            "window_end_frame": self.window_end_frame,
        }
        if self.rim_distance is not None:
            out["rim_distance"] = round(self.rim_distance, 1)
        if self.possessor_bbox is not None:
            out["possessor_bbox"] = [round(v, 1) for v in self.possessor_bbox]
        return out


def probability_curve(windows: Sequence, num_frames: int) -> np.ndarray:
    """Per-frame shot probability, interpolated from per-window scores.

    Each window's probability is attributed to its **centre** frame -- a window votes
    about its middle, not its edges -- and the values between centres are linearly
    interpolated. Frames outside the first/last centre take the nearest value.
    """
    if not windows:
        return np.zeros(num_frames, dtype=float)

    centres = np.array([(w.start_frame + w.end_frame) / 2.0 for w in windows])
    probs = np.array([w.shot_prob for w in windows], dtype=float)
    order = np.argsort(centres)
    return np.interp(np.arange(num_frames), centres[order], probs[order])


def _smooth(values: np.ndarray, window: int) -> np.ndarray:
    """Centred moving average that keeps NaNs out of the result.

    NaN-aware because the ball track has holes; a plain convolution would poison a
    whole `window` of samples around every gap.
    """
    if window <= 1:
        return values
    valid = ~np.isnan(values)
    filled = np.where(valid, values, 0.0)
    kernel = np.ones(window)
    total = np.convolve(filled, kernel, mode="same")
    count = np.convolve(valid.astype(float), kernel, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = total / count
    return np.where(count > 0, out, np.nan)


def ball_vertical_series(
    ball_track: Sequence[Optional[Detection]],
    smooth_frames: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (smoothed ball cy per frame, vertical velocity in px/frame).

    Velocity is in image coordinates, so **negative means the ball is rising**.
    """
    cy = np.full(len(ball_track), np.nan, dtype=float)
    for i, det in enumerate(ball_track):
        if det is not None:
            cy[i] = det.center[1]

    cy_s = _smooth(cy, smooth_frames)
    vy = np.gradient(cy_s)
    return cy_s, vy


def find_ascent_onsets(
    ball_track: Sequence[Optional[Detection]],
    fps: float,
    frame_height: int,
    min_ascent_frames: int = DEFAULT_MIN_ASCENT_FRAMES,
    min_ascent_px_per_sec: float = DEFAULT_MIN_ASCENT_PX_PER_SEC,
    min_rise_px: float = DEFAULT_MIN_RISE_PX,
    smooth_frames: int = 5,
    scene_cuts: Sequence[int] = (),
) -> List[int]:
    """Frames where the ball *begins* a shot-scale upward flight.

    An onset is the first frame of a rising run that clears three bars: it lasts at
    least `min_ascent_frames`, it rises faster than `min_ascent_px_per_sec`, and it
    gains at least `min_rise_px` in total.

    All three matter, and the last two were learned the hard way on real footage:

    * **Duration and total rise separate a shot from a dribble.** Every dribble bounce
      is a rising run. Measured on `finals2025.mp4`, ascent runs are strongly bimodal
      -- median rise 79 px (dribbles), p90 399 px (real launches) -- so an unfiltered
      rule fires ~59 times a minute, which is nonsense for basketball.
    * **Runs never cross a scene cut.** At a camera change the ball's apparent position
      jumps hundreds of pixels; without `scene_cuts` that fabricates launches. One
      confirmed case: a player simply dribbling up court registered a 468 px "ascent"
      that was entirely the cut at frame 803.

    This is still only kinematics. A long high pass or an alley-oop looks like a shot
    here; separating those is the classifier gate's job, not this function's.
    """
    from bed.common.scene_cuts import segments

    cy, _ = ball_vertical_series(ball_track, smooth_frames=smooth_frames)
    scale = frame_height / 1080.0
    per_frame = (min_ascent_px_per_sec * scale) / max(fps, 1e-6)
    rise_floor = min_rise_px * scale

    onsets: List[int] = []
    for seg_start, seg_end in segments(len(cy), scene_cuts):
        seg = cy[seg_start:seg_end]
        if len(seg) < 2:
            continue
        # derivative computed inside the shot only, so no run straddles a cut
        rising = np.nan_to_num(np.gradient(seg), nan=0.0) < -per_frame

        i = 0
        while i < len(rising):
            if not rising[i]:
                i += 1
                continue
            j = i
            while j < len(rising) and rising[j]:
                j += 1
            total_rise = seg[i] - seg[j - 1]
            if j - i >= min_ascent_frames and not np.isnan(total_rise) and total_rise >= rise_floor:
                onsets.append(seg_start + i)
            i = j
    return onsets


def distance_to_rim_after(
    ball_track: Sequence[Optional[Detection]],
    onset: int,
    rim_positions,
    fps: float,
    lookahead_sec: float = DEFAULT_RIM_LOOKAHEAD_SEC,
    limit_frame: Optional[int] = None,
    rim_max_age: int = 30,
) -> Optional[float]:
    """Closest the ball comes to the rim within `lookahead_sec` of a launch.

    `rim_positions` maps frame index -> (x, y); the nearest entry within `rim_max_age`
    frames is used, since the rim is probed sparsely and moves only as the camera pans.
    Returns None when neither ball nor rim is known over the whole lookahead.

    This is what separates a shot from a pass or a hard dribble, and on real footage
    the separation is stark rather than marginal: on finals2025.mp4 the 13 kinematic
    launches split into 6 that come within 50 px of the rim and 7 no closer than 288 px,
    with nothing in between.
    """
    if not rim_positions:
        return None
    end = onset + int(lookahead_sec * fps)
    if limit_frame is not None:
        end = min(end, limit_frame)
    end = min(end, len(ball_track))

    rim_frames = sorted(rim_positions)
    best: Optional[float] = None
    for frame in range(onset, end):
        ball = ball_track[frame]
        if ball is None:
            continue
        nearest = min(rim_frames, key=lambda f: abs(f - frame))
        if abs(nearest - frame) > rim_max_age:
            continue
        rx, ry = rim_positions[nearest][:2]
        distance = float(np.hypot(ball.center[0] - rx, ball.center[1] - ry))
        best = distance if best is None else min(best, distance)
    return best


def find_rim_arrivals(
    ball_track: Sequence[Optional[Detection]],
    rim_positions,
    frame_height: int,
    fps: float,
    max_rim_distance_px: float = DEFAULT_MAX_RIM_DISTANCE_PX,
    min_separation_sec: float = 1.5,
    rim_max_age: int = 30,
) -> List[int]:
    """Frames where the ball arrives at the hoop, one per approach.

    Consecutive near-rim frames are collapsed to the single closest one, and approaches
    within `min_separation_sec` are merged, so one shot yields one arrival.
    """
    if not rim_positions:
        return []
    floor = max_rim_distance_px * (frame_height / 1080.0)
    rim_frames = sorted(rim_positions)

    near: List[Tuple[int, float]] = []
    for frame, ball in enumerate(ball_track):
        if ball is None:
            continue
        nearest = min(rim_frames, key=lambda f: abs(f - frame))
        if abs(nearest - frame) > rim_max_age:
            continue
        rx, ry = rim_positions[nearest][:2]
        distance = float(np.hypot(ball.center[0] - rx, ball.center[1] - ry))
        if distance <= floor:
            near.append((frame, distance))

    arrivals: List[int] = []
    gap = min_separation_sec * fps
    run: List[Tuple[int, float]] = []
    for entry in near:
        if run and entry[0] - run[-1][0] > gap:
            arrivals.append(min(run, key=lambda e: e[1])[0])
            run = []
        run.append(entry)
    if run:
        arrivals.append(min(run, key=lambda e: e[1])[0])
    return arrivals


def backtrack_release(
    cy: np.ndarray,
    arrival: int,
    fps: float,
    segment_start: int = 0,
    max_flight_sec: float = DEFAULT_MAX_FLIGHT_SEC,
    noise_px: float = 2.0,
) -> Optional[int]:
    """Walk back from a rim arrival to the frame the ball was released.

    A shot's ball path is: released, rises to an apex, falls into the hoop (a layup or
    dunk just has the apex at the rim). So the release is found by locating the apex
    before the arrival and then walking back to where that rise began.

    This is why the *first* ascent in a window is the wrong answer. On a drive to the
    basket the ball rises during the dribble-and-gather seconds before the shot; taking
    that as the release was off by ~2 s on real footage. Only the final flight counts.
    """
    low = max(segment_start, arrival - int(max_flight_sec * fps))
    if arrival <= low:
        return None
    window = cy[low:arrival + 1]
    if np.all(np.isnan(window)):
        return None

    apex = low + int(np.nanargmin(window))  # smallest y == highest point
    i = apex
    while i - 1 >= low:
        previous, current = cy[i - 1], cy[i]
        if np.isnan(previous) or np.isnan(current):
            i -= 1
            continue
        if previous < current - noise_px:  # ball was already higher: rise has ended
            break
        i -= 1
    return i


def release_from_curve(values: Sequence[float], edges: Sequence[int]) -> Tuple[int, float]:
    """Pick the release frame from a precomputed P(shot)-vs-trailing-edge curve.

    Split out from `release_from_window_edge` so the curve can come from windows of a
    length other than the gate's. Detection and timing want different window lengths --
    5 s maximises detection AUC, ~3-4 s maximises the timing edge -- so the timing pass
    runs its own short-window inference rather than reusing the gate's windows.
    """
    from bed.shot_classification.outcome import changepoint

    index, strength = changepoint(np.asarray(values, dtype=float))
    return int(edges[min(index, len(edges) - 1)]), float(strength)


def release_from_window_edge(
    windows: Sequence,
    arrival_frame: int,
    fps: float,
    search_back_sec: float = 4.0,
    search_forward_sec: float = 0.5,
) -> Optional[Tuple[int, float, List[float], List[int]]]:
    """Time a shot's release from the window classifier's rising edge, not kinematics.

    A window's TRAILING EDGE crossing the release is the moment the window first contains
    the shot, so P(shot) should step up there. This is the same mechanism that times the
    make in `bed.shot_classification.outcome`, applied to the release.

    It requires the classifier to have a real off-state: windows that do not contain the
    shot must score differently from ones that do. On continuous footage this one fires on
    ~64% of windows, so that baseline may not exist and the step may be absent -- which is
    exactly what the returned `edge_strength` reports. A small value means no usable edge,
    not a confident answer.

    Returns (release_frame, edge_strength, curve, trailing_edges) or None.
    """
    from bed.shot_classification.outcome import changepoint

    by_end = sorted((w.end_frame, w.shot_prob) for w in windows)
    low = arrival_frame - int(search_back_sec * fps)
    high = arrival_frame + int(search_forward_sec * fps)
    selected = [(end, prob) for end, prob in by_end if low <= end <= high]
    if len(selected) < 4:
        return None

    edges = [end for end, _ in selected]
    values = np.array([prob for _, prob in selected])
    index, strength = changepoint(values)
    return edges[min(index, len(edges) - 1)], strength, values.tolist(), edges


def _positive_regions(curve: np.ndarray, threshold: float) -> List[Tuple[int, int]]:
    """Contiguous [start, end] frame ranges where the curve is at or above threshold."""
    above = curve >= threshold
    regions: List[Tuple[int, int]] = []
    i = 0
    while i < len(above):
        if not above[i]:
            i += 1
            continue
        j = i
        while j < len(above) and above[j]:
            j += 1
        regions.append((i, j - 1))
        i = j
    return regions


def locate_shots(
    windows: Sequence,
    ball_track: Sequence[Optional[Detection]],
    fps: float,
    frame_height: int,
    possession_spans: Sequence = (),
    threshold: float = 0.5,
    min_separation_sec: float = 1.5,
    possession_tolerance_sec: float = 0.5,
    min_ascent_frames: int = DEFAULT_MIN_ASCENT_FRAMES,
    min_ascent_px_per_sec: float = DEFAULT_MIN_ASCENT_PX_PER_SEC,
    min_rise_px: float = DEFAULT_MIN_RISE_PX,
    scene_cuts: Sequence[int] = (),
    rim_positions=None,
    max_rim_distance_px: float = DEFAULT_MAX_RIM_DISTANCE_PX,
    rim_lookahead_sec: float = DEFAULT_RIM_LOOKAHEAD_SEC,
    max_flight_sec: float = DEFAULT_MAX_FLIGHT_SEC,
    require_gate: bool = True,
) -> List[ShotEvent]:
    """Turn window scores + a ball track into discrete shots timed to the release.

    The classifier gates *where* to look; each **ball launch** inside a positive region
    becomes one candidate event, tagged with how well it is evidenced:

    * ``possession_end+ascent`` -- the launch coincides within `possession_tolerance_sec`
      with a possession span ending. Strongest evidence: the ball both left a player and
      started flying up.
    * ``ascent`` -- a launch with no possession span lining up (the bbox/pose possessor
      rules are strict and often report nothing on sparse footage).
    * ``peak_only`` -- no launch anywhere in the region, so the region's argmax is all
      that is left. Accurate only to about +/- window_sec/2; flagged so callers can drop
      it rather than mistake it for a timed release.

    Candidates within `min_separation_sec` are then suppressed, best-evidenced first.
    """
    num_frames = len(ball_track)
    curve = probability_curve(windows, num_frames)
    cy, _ = ball_vertical_series(ball_track)
    onsets = np.array(
        find_ascent_onsets(
            ball_track, fps, frame_height,
            min_ascent_frames=min_ascent_frames,
            min_ascent_px_per_sec=min_ascent_px_per_sec,
            min_rise_px=min_rise_px,
            scene_cuts=scene_cuts,
        ),
        dtype=int,
    )
    span_ends = np.array([s.end_frame for s in possession_spans], dtype=int)
    tol = possession_tolerance_sec * fps
    rim_floor = max_rim_distance_px * (frame_height / 1080.0)

    if rim_positions:
        return _locate_via_rim(
            curve, ball_track, cy, fps, frame_height, possession_spans, span_ends, tol,
            threshold, min_separation_sec, scene_cuts, rim_positions,
            max_rim_distance_px, max_flight_sec, min_rise_px, require_gate,
        )

    events: List[ShotEvent] = []
    for start, end in _positive_regions(curve, threshold):
        peak = int(start + np.argmax(curve[start:end + 1]))
        in_region = onsets[(onsets >= start) & (onsets <= end)] if onsets.size else np.array([], int)

        if not in_region.size:
            # no launch anywhere in the region: all we can say is "somewhere near the
            # peak", which the window width limits to about +/- window_sec/2
            fallback = _event(peak, curve, "peak_only", start, end, possession_spans, fps, tol)
            fallback.timing_reliable = False  # +/- window_sec/2 at best
            events.append(fallback)
            continue

        # One event per launch, NOT one per region. A region is only ever one shot when
        # the gate is sharp; on continuous footage the classifier saturates and a single
        # "positive region" can span the whole clip, so keying off regions would collapse
        # every shot in the video into one event.
        for frame in in_region:
            frame = int(frame)
            rim_distance = distance_to_rim_after(
                ball_track, frame, rim_positions, fps,
                lookahead_sec=rim_lookahead_sec,
                limit_frame=_segment_end(frame, len(ball_track), scene_cuts),
            )
            if rim_positions and (rim_distance is None or rim_distance > rim_floor):
                continue  # went up, but never to the hoop: a pass or a dribble

            corroborated = span_ends.size and np.min(np.abs(span_ends - frame)) <= tol
            evidence = "possession_end+ascent" if corroborated else "ascent"
            event = _event(frame, curve, evidence, start, end, possession_spans, fps, tol)
            event.rim_distance = rim_distance
            event.timing_reliable = not _at_segment_start(frame, scene_cuts)
            events.append(event)

    return suppress_close_events(events, min_separation_sec * fps)


def _locate_via_rim(
    curve, ball_track, cy, fps, frame_height, possession_spans, span_ends, tol,
    threshold, min_separation_sec, scene_cuts, rim_positions, max_rim_distance_px,
    max_flight_sec, min_rise_px, require_gate,
) -> List[ShotEvent]:
    """Rim-arrival-first localisation, used whenever a rim track is available.

    Strictly better than scanning for ball launches, for two reasons both found on real
    footage: arriving at the hoop is what makes an event a *shot* (a pass or a dribble
    never does it), and backtracking from the arrival finds the *final* flight rather
    than the first rise -- which on a drive to the basket is the dribble, two seconds
    early.
    """
    rise_floor = min_rise_px * (frame_height / 1080.0)
    events: List[ShotEvent] = []

    for arrival in find_rim_arrivals(
        ball_track, rim_positions, frame_height, fps,
        max_rim_distance_px=max_rim_distance_px, min_separation_sec=min_separation_sec,
    ):
        segment_start = _segment_start(arrival, len(ball_track), scene_cuts)
        release = backtrack_release(cy, arrival, fps, segment_start=segment_start,
                                    max_flight_sec=max_flight_sec)
        if release is None:
            continue

        apex = release + int(np.nanargmin(cy[release:arrival + 1])) if arrival > release else release
        rise = cy[release] - cy[apex]
        if np.isnan(rise) or rise < rise_floor:
            continue  # the ball reached the rim without ever climbing: not a shot arc

        if require_gate and curve[release] < threshold:
            continue

        corroborated = span_ends.size and np.min(np.abs(span_ends - release)) <= tol
        event = _event(int(release), curve,
                       "possession_end+ascent" if corroborated else "ascent",
                       int(segment_start), int(arrival), possession_spans, fps, tol)
        event.rim_distance = distance_to_rim_after(
            ball_track, int(release), rim_positions, fps,
            lookahead_sec=max_flight_sec + 1.0,
            limit_frame=_segment_end(int(release), len(ball_track), scene_cuts),
        )
        # a release pinned to the very start of a shot began off-camera before the cut
        event.timing_reliable = release > segment_start + 1
        events.append(event)

    return suppress_close_events(events, min_separation_sec * fps)


def _segment_start(frame: int, num_frames: int, scene_cuts: Sequence[int]) -> int:
    from bed.common.scene_cuts import segments

    for start, end in segments(num_frames, scene_cuts):
        if start <= frame < end:
            return start
    return 0


def _segment_end(frame: int, num_frames: int, scene_cuts: Sequence[int]) -> int:
    """End of the camera shot containing `frame` -- a ball can't be followed past it."""
    from bed.common.scene_cuts import segments

    for start, end in segments(num_frames, scene_cuts):
        if start <= frame < end:
            return end
    return num_frames


def _at_segment_start(frame: int, scene_cuts: Sequence[int], tolerance: int = 2) -> bool:
    """True when a launch coincides with a camera change.

    The broadcast has cut to an angle that already shows the ball flying, so the real
    release is off-camera before the cut and this frame is not it.
    """
    return any(abs(frame - cut) <= tolerance for cut in scene_cuts)


def _event(release, curve, evidence, start, end, possession_spans, fps, tol) -> ShotEvent:
    possessor = None
    for span in possession_spans:
        if span.start_frame <= release <= span.end_frame + tol:
            possessor = span.box_at(min(release, span.end_frame))
            break
    return ShotEvent(
        release_frame=release,
        release_time=release / fps,
        confidence=float(curve[release]),
        evidence=evidence,
        window_start_frame=start,
        window_end_frame=end,
        possessor_bbox=possessor,
    )


#: NMS preference order. Confidence alone is a poor tiebreak once the gate saturates
#: (every candidate sits at ~0.98), so better-evidenced events win first.
_EVIDENCE_RANK = {"possession_end+ascent": 2, "ascent": 1, "peak_only": 0}


def suppress_close_events(events: Sequence[ShotEvent], min_separation_frames: float) -> List[ShotEvent]:
    """Greedy non-maximum suppression over release frames, best-evidenced first."""
    kept: List[ShotEvent] = []
    for event in sorted(events, key=lambda e: (-_EVIDENCE_RANK.get(e.evidence, 0), -e.confidence)):
        if all(abs(event.release_frame - k.release_frame) >= min_separation_frames for k in kept):
            kept.append(event)
    return sorted(kept, key=lambda e: e.release_frame)
