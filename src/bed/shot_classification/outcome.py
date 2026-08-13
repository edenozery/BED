"""Made-vs-missed for a detected shot, timed by a rising edge.

The classifier (`shot_outcome.slowfast_rim`) is a whole-clip model: one label per ~5.2 s
rim-centered clip, with no timing supervision. It cannot say *when* the ball went through.

But it can be made to, by sliding a window of its own trained length forward past a
detected shot and watching where its output moves. Measured on 120 held-out clips, as a
function of where the window's trailing edge sits relative to the ball reaching the rim:

    window end rel. make   -0.5   -0.25  +0.0   +0.125  +0.25  +0.5   +1.0
    P(made) | true made    0.347  0.366  0.355  0.664   0.716  0.777  0.809
    P(made) | true missed  0.330  0.352  0.353  0.314   0.278  0.259  0.217
    separation             0.017  0.014  0.003  0.350   0.437  0.518  0.591

Two things make this usable:

* **The model reads the outcome, not the trajectory.** Separation is 0.003 while the
  outcome is outside the window -- it genuinely cannot tell a make from a miss from the
  shot's flight. So the step marks the *make*, not the shot.
* **The step is sharp**, resolving within 0.125 s (~4 frames at 30 fps).

While the outcome is outside the window both classes sit near `NEUTRAL_PROB` -- the model
reads "no ball through the net" as missed, which is what creates the edge in the first
place.

Timing therefore comes from the steepest point of the probability curve, and the label
from a window positioned the way training clips were (the resolution about 66% of the way
through). Note this path uses **no ball detection at all**: rim crops come from rim
detection only.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List, Optional, Sequence

import numpy as np
import torch

#: Output when the outcome has not yet entered the window (measured, both classes).
NEUTRAL_PROB = 0.35
#: Training clips were 320 px crops of 1280x720; scaled by frame height so the rim keeps
#: the same relative size on other resolutions.
REFERENCE_HEIGHT = 720
REFERENCE_CROP_PX = 320
#: The model's trained clip length, and where the outcome sat within it (median 3.43 s of
#: 5.2 s). The label window is positioned to reproduce that.
WINDOW_SEC = 5.2
RESOLUTION_POSITION = 0.66
DEFAULT_STRIDE_SEC = 0.125
#: If the windows covering the first `MIN_FLIGHT_SEC` already average this far ABOVE
#: neutral, their trailing 5.2 s still covers a previous play's make and the timing cannot
#: be trusted. Only the upward direction counts -- a curve starting LOW is just the normal
#: "no outcome in the window yet" state, which this originally mis-flagged.
CONTAMINATION_MARGIN = 0.20
#: A shot cannot resolve at the rim sooner than this after release, so the changepoint is
#: not searched before it. Without this the detector latched onto contaminated early
#: windows and reported a resolution 0.14 s after release.
MIN_FLIGHT_SEC = 0.4
DEFAULT_SEARCH_SEC = 4.0


@dataclass
class ShotOutcome:
    """Outcome of one detected shot."""

    made: bool
    probability: float
    #: frame at which the ball resolved at the rim, from the steepest point of the curve
    resolution_frame: int
    resolution_time: float
    #: how far the curve moved away from NEUTRAL_PROB; small means the window never saw
    #: an outcome and the call is unreliable
    edge_strength: float
    #: False when the first window already contained a previous play's outcome, so the
    #: resolution time is not trustworthy (the label usually still is)
    timing_reliable: bool
    curve: List[float]
    curve_frames: List[int]

    def to_dict(self) -> dict:
        out = asdict(self)
        out["probability"] = round(self.probability, 4)
        out["resolution_time"] = round(self.resolution_time, 3)
        out["edge_strength"] = round(self.edge_strength, 4)
        out["curve"] = [round(v, 4) for v in self.curve]
        return out


def changepoint(values: np.ndarray, first: int = 1) -> tuple:
    """Index of the single best step in a probability curve, plus its size.

    Chooses the split maximising |mean(after) - mean(before)| rather than the largest
    single jump. On real footage `argmax(|diff|)` latched onto a noise wobble *after* the
    true transition and reported a resolution 1.3 s late; averaging both sides is
    insensitive to isolated spikes.
    """
    best_index, best_gap = max(1, first), 0.0
    for i in range(max(1, first), len(values)):
        gap = abs(values[i:].mean() - values[:i].mean())
        if gap > best_gap:
            best_index, best_gap = i, gap
    return best_index, float(best_gap)


def rim_track_from_sparse(rim_positions, num_frames: int):
    """Build a per-frame `RimTrack` from sparsely probed rim detections.

    The pipeline probes the rim every few frames (it barely moves), while cropping needs
    a position for every frame. Reuses the same cleaning as the clip path so the crops
    match what the model was trained on.
    """
    from bed.data_prep.rim_boxes import rim_track_from_boxes

    boxes = np.zeros((num_frames, 5), dtype=float)
    for frame, position in rim_positions.items():
        index = int(frame)
        if 0 <= index < num_frames:
            x, y = float(position[0]), float(position[1])
            boxes[index] = [x - 18, y - 8, x + 18, y + 8, 1.0]
    return rim_track_from_boxes(boxes)


class ShotOutcomeClassifier:
    """Wraps the rim-centered SlowFast made/missed model for use on continuous video."""

    def __init__(self, version: str = "latest", device: Optional[str] = None):
        from bed.common.config import resolve_device
        from bed.common.registry import ModelRegistry
        from bed.training.train_video_clip import build_model

        entry = ModelRegistry().get("shot_outcome", "slowfast_rim", version)
        if entry.path is None or not entry.path.exists():
            raise FileNotFoundError(f"Made/missed weights not available ({entry.path}).")
        self.device = torch.device(resolve_device(device))
        checkpoint = torch.load(entry.path, map_location=self.device, weights_only=False)
        config = checkpoint.get("config", {}) or {}
        self.num_frames = config.get("num_frames", 32)
        self.resize = config.get("resize", 112)

        self.model = build_model("slowfast", num_frames=self.num_frames, num_classes=2)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device).eval()

    def _window(self, frames, rim, end_frame: int, fps: float, crop_px: int) -> torch.Tensor:
        from bed.data_prep.crop_clips import crop_around
        from bed.data_prep.rim_centric import IMAGENET_MEAN, IMAGENET_STD

        start = end_frame - int(WINDOW_SEC * fps)
        indices = np.linspace(start, end_frame - 1, self.num_frames)
        crops = []
        for value in indices:
            i = int(np.clip(round(value), 0, len(frames) - 1))
            crops.append(crop_around(frames[i], rim.at(i), crop_px, self.resize))
        x = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float() / 255.0
        x = x[:, [2, 1, 0]]  # BGR -> RGB
        return (x - IMAGENET_MEAN) / IMAGENET_STD

    @torch.no_grad()
    def classify_shot(
        self,
        frames: Sequence[np.ndarray],
        rim,
        release_frame: int,
        fps: float,
        search_sec: float = DEFAULT_SEARCH_SEC,
        stride_sec: float = DEFAULT_STRIDE_SEC,
        crop_px: Optional[int] = None,
    ) -> Optional[ShotOutcome]:
        """Score a detected shot and time its resolution.

        Windows of the model's trained length are slid so their trailing edge walks from
        `release_frame` to `release_frame + search_sec`. The steepest point of the
        resulting curve is where the outcome entered the window, i.e. when the ball
        resolved at the rim. The label then comes from a window positioned the way the
        training clips were, rather than from the sliding windows themselves -- a window
        whose trailing edge sits just past the make has the outcome at ~100% of its
        length, which is not the distribution the model was trained on.
        """
        if crop_px is None:
            crop_px = int(round(REFERENCE_CROP_PX * frames[0].shape[0] / REFERENCE_HEIGHT))

        stride = max(1, int(round(stride_sec * fps)))
        ends = list(range(release_frame, min(len(frames), release_frame + int(search_sec * fps)), stride))
        if len(ends) < 3:
            return None

        curve = [float(torch.softmax(self.model(self._window(frames, rim, e, fps, crop_px)
                                                .unsqueeze(0).to(self.device)), dim=1)[0, 1])
                 for e in ends]

        values = np.array(curve)
        earliest = int(round(MIN_FLIGHT_SEC / stride_sec))
        step, edge_strength = changepoint(values, first=earliest)
        resolution_frame = ends[min(step, len(ends) - 1)]

        # A window ends at `release + offset` but starts 5.2 s EARLIER, so the first few
        # windows can still contain the previous play's outcome. When that happens the
        # curve starts far from neutral and the step is contaminated -- measured on real
        # footage, two of seven shots. Flag it rather than report a confident time.
        contaminated = bool(values[:max(1, earliest)].mean() > NEUTRAL_PROB + CONTAMINATION_MARGIN)

        # label from a training-shaped window: resolution at ~66% of the way through
        label_end = resolution_frame + int(round(WINDOW_SEC * (1 - RESOLUTION_POSITION) * fps))
        label_end = int(np.clip(label_end, int(WINDOW_SEC * fps) + 1, len(frames)))
        probability = float(torch.softmax(
            self.model(self._window(frames, rim, label_end, fps, crop_px).unsqueeze(0).to(self.device)),
            dim=1)[0, 1])

        return ShotOutcome(
            made=probability >= 0.5,
            probability=probability,
            resolution_frame=resolution_frame,
            resolution_time=resolution_frame / fps,
            edge_strength=edge_strength,
            timing_reliable=not contaminated,
            curve=curve,
            curve_frames=ends,
        )
