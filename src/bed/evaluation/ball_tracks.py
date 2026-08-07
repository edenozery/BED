"""Ground-truth ball trajectories and absolute tracking accuracy.

The repo has ground-truth *boxes* for detection (per-image, independent) but nothing
for tracking, which needs the ball's position across *consecutive* frames including
the ones where it's occluded or blurred -- exactly the frames a tracker exists to
handle. This module defines that missing annotation format and the metrics over it.

**Annotations record a centre, not a box.** Clicking one point is several times
faster to label than dragging a box, and every tracking metric here is a distance
between predicted and true centres, so box extents would go unused.

**`visible` is a first-class field.** A frame where the ball is genuinely off-screen
or fully occluded is not a tracker failure -- reporting no ball there is *correct*.
Without that distinction, recall and false-positive rate are both meaningless, and
a tracker that hallucinates a ball on every frame would look perfect on recall.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from bed.common.detections import Detection


@dataclass
class BallAnnotation:
    """Ground truth for one frame."""

    frame: int
    visible: bool
    cx: Optional[float] = None
    cy: Optional[float] = None
    #: approximate ball radius in pixels; used to scale the "close enough" tolerance
    radius: Optional[float] = None

    @property
    def center(self) -> Optional[Tuple[float, float]]:
        if not self.visible or self.cx is None or self.cy is None:
            return None
        return (self.cx, self.cy)


def write_annotations(annotations: Sequence[BallAnnotation], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for annotation in sorted(annotations, key=lambda a: a.frame):
            f.write(json.dumps({k: v for k, v in asdict(annotation).items() if v is not None}) + "\n")


def read_annotations(path: Path) -> List[BallAnnotation]:
    annotations = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                annotations.append(BallAnnotation(**json.loads(line)))
    return annotations


@dataclass
class TrackingMetrics:
    """Absolute tracking accuracy: how often the ball is located, and how far off."""

    frames_evaluated: int
    visible_frames: int
    invisible_frames: int

    #: of frames where the ball IS visible, fraction the tracker located within tolerance
    accuracy: float
    #: of frames where the ball is visible, fraction the tracker reported *any* position
    recall: float
    #: of frames where the ball is NOT visible, fraction the tracker wrongly reported one
    false_positive_rate: float
    #: centre error over frames where the tracker reported a position and the ball was visible
    median_error_px: float
    mean_error_px: float
    p90_error_px: float

    def format(self) -> str:
        return (
            f"frames={self.frames_evaluated} (visible {self.visible_frames}, "
            f"not visible {self.invisible_frames})\n"
            f"  accuracy (located within tolerance) : {self.accuracy:.3f}\n"
            f"  recall   (reported any position)    : {self.recall:.3f}\n"
            f"  false positives on invisible frames : {self.false_positive_rate:.3f}\n"
            f"  centre error px  median={self.median_error_px:.1f} "
            f"mean={self.mean_error_px:.1f} p90={self.p90_error_px:.1f}"
        )


def evaluate_tracking(
    predictions: Sequence[Optional[Detection]],
    annotations: Sequence[BallAnnotation],
    tolerance_px: Optional[float] = None,
    tolerance_radii: float = 2.0,
) -> TrackingMetrics:
    """Score a per-frame predicted trajectory against ground truth.

    `predictions[i]` is the tracker's output for frame i (None = no ball reported).

    A prediction counts as correct when its centre is within tolerance of the true
    centre. Tolerance defaults to `tolerance_radii` x the annotated ball radius
    rather than a fixed pixel count, because a fixed threshold is far stricter on
    distant/small balls than on close ones; pass `tolerance_px` to override.
    """
    by_frame: Dict[int, BallAnnotation] = {a.frame: a for a in annotations}

    visible = invisible = 0
    located = reported_when_visible = false_positives = 0
    errors: List[float] = []

    for frame_idx, annotation in sorted(by_frame.items()):
        if frame_idx >= len(predictions):
            continue
        prediction = predictions[frame_idx]
        truth = annotation.center

        if truth is None:
            invisible += 1
            if prediction is not None:
                false_positives += 1
            continue

        visible += 1
        if prediction is None:
            continue

        reported_when_visible += 1
        px, py = prediction.center
        error = float(np.hypot(px - truth[0], py - truth[1]))
        errors.append(error)

        if tolerance_px is not None:
            tolerance = tolerance_px
        else:
            radius = annotation.radius if annotation.radius else 10.0
            tolerance = tolerance_radii * radius
        if error <= tolerance:
            located += 1

    return TrackingMetrics(
        frames_evaluated=visible + invisible,
        visible_frames=visible,
        invisible_frames=invisible,
        accuracy=located / visible if visible else 0.0,
        recall=reported_when_visible / visible if visible else 0.0,
        false_positive_rate=false_positives / invisible if invisible else 0.0,
        median_error_px=float(np.median(errors)) if errors else float("nan"),
        mean_error_px=float(np.mean(errors)) if errors else float("nan"),
        p90_error_px=float(np.percentile(errors, 90)) if errors else float("nan"),
    )
