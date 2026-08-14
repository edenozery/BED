"""Shot events on continuous footage: when a shot is released, and whether it went in.

Two stages, each a separate model looking at a different crop:

* `detect_releases` -- the 1.5 s release model (`shot_detection.release_slowfast`) slid
  across the video, on **ball-centered** crops. Detection and timing both come from its
  probability curve; there is no rim dependency and no kinematics.
* `classify_outcomes` -- the rim-centered made/missed model
  (`shot_outcome.slowfast_rim`) slid past each release, on **rim-centered** crops. The
  steepest point of its curve is when the ball resolved at the rim.

So each shot carries two independently-derived timestamps.

**Why not the shot classifier.** `shot_classification.slowfast` answers "is there a shot
in this 5 s window" at 0.9265, but on continuous footage it fires on ~93% of frames: a
5 s window containing a shot anywhere scores high, so its response is a plateau as wide as
the window and its argmax is +/- 2.5 s. The release model's window is 1.5 s and was
trained with the release at its centre, which is what makes an edge exist to time.

Ported from `scripts/release_detect.py`, which hardcoded a single video's cache path and
its hand-labelled release frames. Behaviour is unchanged -- `tests/unit/test_pipeline_events.py`
pins the run-to-frame rules, and `bed analyze` reproduces that script's output exactly.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

#: The release model's trained window, and the sliding stride used to scan with it.
WINDOW_SEC = 1.5
STRIDE_SEC = 0.1
#: Crop size the release model was trained on, at the reference resolution.
REFERENCE_CROP_PX = 560
REFERENCE_HEIGHT = 720
DEFAULT_THRESHOLD = 0.5
#: Windows that must be STRICTLY consecutive above threshold. Bridging sub-threshold dips
#: chained isolated spikes into apparently-sustained runs and was the source of every
#: false positive. Measured on 50 labelled clips this value barely matters (recall is flat
#: from 5 to 12); it only looked load-bearing on a single video.
DEFAULT_MIN_CONSECUTIVE = 5
#: Two releases closer than this are the same shot seen twice.
DEFAULT_MIN_SEPARATION_SEC = 2.0
PLACEMENTS = ("middle", "halfmax", "centroid", "edge", "start", "peak")
DEFAULT_PLACEMENT = "middle"
DEFAULT_HALFMAX_FRAC = 0.4


@dataclass
class Release:
    """One detected shot release."""

    frame: int
    time: float
    probability: float
    #: first and last frame of the above-threshold run this was placed within
    run: List[int]
    run_length: int
    placement: str

    def to_dict(self) -> dict:
        out = asdict(self)
        out["time"] = round(self.time, 3)
        out["probability"] = round(self.probability, 4)
        return out


@dataclass
class ShotEvent:
    """A release plus its outcome, when one could be determined."""

    release: Release
    outcome: Optional[object] = None
    curve: List[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        out = {"release": self.release.to_dict()}
        if self.outcome is not None:
            out["outcome"] = self.outcome.to_dict()
            out["flight_sec"] = round(self.outcome.resolution_time - self.release.time, 3)
        return out


def place_in_run(centres: Sequence[int], probs: Sequence[float], lo: int, hi: int,
                 placement: str, threshold: float, half_window: int,
                 halfmax_frac: float = DEFAULT_HALFMAX_FRAC) -> float:
    """Frame of the release, given a run of above-threshold windows `[lo, hi]`.

    The model begins responding when its window END reaches the release, so estimators
    anchored to the RISING side of a run must add `half_window`; ones anchored to the
    run's centre must not, because the two ends' offsets cancel.

    `middle` ships. It is not the most accurate -- on 25 random hand-labelled clips
    halfmax lands within +/-5 frames 76% of the time against middle's 52% -- but it is the
    owner's explicit choice after visual comparison. See CLAUDE.md.
    """
    if placement == "middle":
        return centres[(lo + hi) // 2]
    if placement == "peak":
        return centres[max(range(lo, hi + 1), key=lambda k: probs[k])]
    if placement == "centroid":
        weights = np.asarray(probs[lo:hi + 1], dtype=float)
        return float(np.average(np.asarray(centres[lo:hi + 1], dtype=float), weights=weights))
    if placement == "halfmax":
        level = threshold + halfmax_frac * (max(probs[lo:hi + 1]) - threshold)
        cross = next((k for k in range(lo, hi + 1) if probs[k] >= level), lo)
        return centres[cross] + half_window
    if placement == "start":
        return centres[lo]
    if placement == "edge":
        return centres[lo] + half_window
    raise ValueError(f"Unknown placement '{placement}'. Choices: {PLACEMENTS}")


def runs_above(probs: Sequence[float], threshold: float, min_consecutive: int):
    """Index pairs of every run of at least `min_consecutive` consecutive values >= threshold."""
    out, i = [], 0
    while i < len(probs):
        if probs[i] < threshold:
            i += 1
            continue
        j = i
        while j < len(probs) and probs[j] >= threshold:
            j += 1
        if j - i >= min_consecutive:
            out.append((i, j - 1))
        i = j
    return out


class ReleaseDetector:
    """The 1.5 s release model, slid across a video with scene cuts respected."""

    def __init__(self, version: str = "latest", device: Optional[str] = None,
                 checkpoint: Optional[str] = None):
        from bed.common.config import resolve_device
        from bed.common.registry import ModelRegistry
        from bed.training.train_video_clip import build_model

        if checkpoint is None:
            entry = ModelRegistry().get("shot_detection", "release_slowfast", version)
            if entry.path is None or not entry.path.exists():
                raise FileNotFoundError(f"Release model weights not available ({entry.path}).")
            checkpoint = str(entry.path)
        self.device = torch.device(resolve_device(device))
        ck = torch.load(checkpoint, map_location=self.device, weights_only=False)
        config = ck.get("config", {}) or {}
        self.num_frames = config.get("num_frames", 32)
        self.resize = config.get("resize", 112)
        self.model = build_model("slowfast", num_frames=self.num_frames, num_classes=2)
        self.model.load_state_dict(ck["model_state_dict"])
        self.model.to(self.device).eval()

    def _window(self, frames, ball_lookup, centre: int, half: int, crop_px: int):
        from bed.data_prep.crop_clips import crop_around
        from bed.data_prep.rim_centric import IMAGENET_MEAN, IMAGENET_STD

        indices = np.linspace(centre - half, centre + half - 1, self.num_frames)
        last, crops = None, []
        for value in indices:
            i = int(np.clip(round(value), 0, len(frames) - 1))
            found = ball_lookup(i)
            if found is not None:
                last = found
            position = last or (frames[i].shape[1] / 2, frames[i].shape[0] / 2)
            crops.append(crop_around(frames[i], position, crop_px, self.resize))
        x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float() / 255.0
        return (x[:, [2, 1, 0]] - IMAGENET_MEAN) / IMAGENET_STD

    @torch.no_grad()
    def curve(self, frames, ball_by_frame, scene_cuts: Sequence[int], fps: float,
              window_sec: float = WINDOW_SEC, stride_sec: float = STRIDE_SEC,
              batch: int = 16, progress=None):
        """P(release) at every window that fits entirely inside one scene-cut segment.

        Windows straddling a cut are never evaluated: their content is two unrelated
        scenes, so the model's output on them is meaningless rather than merely noisy.
        """
        half = int(window_sec * fps) // 2
        # ROUND, not int(). A container reporting 29.993 fps instead of 30.0 makes
        # int(0.1 * fps) truncate 2.9993 to 2, silently scanning 50% denser than asked and
        # putting the window grid on entirely different frames. Two files holding the
        # SAME footage were measured disagreeing by 2-3 frames on every release for this
        # reason alone; on the shared windows the curve was bit-identical.
        stride = max(1, round(stride_sec * fps))
        crop_px = int(round(REFERENCE_CROP_PX * frames[0].shape[0] / REFERENCE_HEIGHT))

        # nearest stored ball position, tolerating the track's own sampling stride --
        # tracks are keyed on even frames, so an exact lookup silently matches nothing
        keys = sorted(i for i, d in enumerate(ball_by_frame) if d is not None)

        def ball_lookup(i):
            if not keys:
                return None
            nearest = min(keys, key=lambda k: abs(k - i))
            return ball_by_frame[nearest].center if abs(nearest - i) <= 2 else None

        bounds = [0] + [c for c in sorted(scene_cuts) if 0 < c < len(frames)] + [len(frames)]
        segments = [(a, b) for a, b in zip(bounds, bounds[1:]) if b > a]
        plan = [(centre, a) for a, b in segments for centre in range(a + half, b - half, stride)]

        probs: List[float] = []
        for i in range(0, len(plan), batch):
            chunk = plan[i:i + batch]
            x = torch.stack([self._window(frames, ball_lookup, c, half, crop_px)
                             for c, _a in chunk]).to(self.device)
            probs.extend(float(v) for v in torch.softmax(self.model(x), dim=1)[:, 1].cpu())
            if progress:
                progress(min(i + batch, len(plan)), len(plan))
        return plan, np.asarray(probs), half, segments


def releases_from_curve(plan, probs, half: int, fps: float,
                        threshold: float = DEFAULT_THRESHOLD,
                        min_consecutive: int = DEFAULT_MIN_CONSECUTIVE,
                        placement: str = DEFAULT_PLACEMENT,
                        halfmax_frac: float = DEFAULT_HALFMAX_FRAC,
                        min_separation_sec: float = DEFAULT_MIN_SEPARATION_SEC) -> List[Release]:
    """Turn the scanned curve into releases: runs per segment, then one frame per run."""
    by_segment: Dict[int, List] = {}
    for (centre, segment_start), p in zip(plan, probs):
        by_segment.setdefault(segment_start, []).append((centre, float(p)))

    candidates: List[Release] = []
    for segment_start, samples in by_segment.items():
        samples.sort()
        centres = [c for c, _p in samples]
        values = [p for _c, p in samples]
        for lo, hi in runs_above(values, threshold, min_consecutive):
            frame = place_in_run(centres, values, lo, hi, placement, threshold, half,
                                 halfmax_frac)
            peak = max(range(lo, hi + 1), key=lambda k: values[k])
            candidates.append(Release(frame=int(round(frame)), time=float(frame) / fps,
                                      probability=values[peak],
                                      run=[int(centres[lo]), int(centres[hi])],
                                      run_length=hi - lo + 1, placement=placement))

    # highest-probability first, so a weaker duplicate of the same shot is the one dropped
    candidates.sort(key=lambda r: -r.probability)
    kept: List[Release] = []
    for candidate in candidates:
        if all(abs(candidate.frame - k.frame) >= min_separation_sec * fps for k in kept):
            kept.append(candidate)
    kept.sort(key=lambda r: r.frame)
    return kept


def detect_releases(ctx, *, threshold: float = DEFAULT_THRESHOLD,
                    min_consecutive: int = DEFAULT_MIN_CONSECUTIVE,
                    placement: str = DEFAULT_PLACEMENT,
                    window_sec: float = WINDOW_SEC, stride_sec: float = STRIDE_SEC,
                    batch: int = 16, detector: Optional[ReleaseDetector] = None,
                    progress=None, refresh: bool = False):
    """Detect and time every shot release in a `VideoContext`. Returns `(releases, plan, probs)`."""
    from bed.pipeline import stages

    detector = detector or ReleaseDetector()
    plan, probs, half, _segments = detector.curve(
        ctx.frames, stages.ball_by_frame(ctx, refresh=refresh),
        stages.scene_cuts(ctx, refresh=refresh), ctx.fps,
        window_sec=window_sec, stride_sec=stride_sec, batch=batch, progress=progress)
    releases = releases_from_curve(plan, probs, half, ctx.fps, threshold=threshold,
                                   min_consecutive=min_consecutive, placement=placement)
    return releases, plan, probs


def classify_outcomes(ctx, releases: Sequence[Release], *, stride_sec: float = 0.125,
                      search_sec: float = 4.0, classifier=None, refresh: bool = False,
                      progress=None) -> List[ShotEvent]:
    """Made/missed plus a resolution time for each release.

    The outcome model is a whole-clip classifier with no timing supervision; sliding it
    works because it reads the *outcome* rather than the flight (measured separation is
    0.003 while the resolution is outside its window, 0.52 once inside).
    """
    from bed.pipeline import stages
    from bed.shot_classification.outcome import ShotOutcomeClassifier

    classifier = classifier or ShotOutcomeClassifier()
    rim = stages.rim_track(ctx, refresh=refresh)
    events = []
    for n, release in enumerate(releases, 1):
        outcome = classifier.classify_shot(ctx.frames, rim, release.frame, ctx.fps,
                                           search_sec=search_sec, stride_sec=stride_sec)
        events.append(ShotEvent(release=release, outcome=outcome))
        if progress:
            progress(n, len(releases), events[-1])
    return events
