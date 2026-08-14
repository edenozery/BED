"""Annotated video for a `bed analyze` run: releases, outcomes, and the curve behind them.

The bottom strip shows the release model's P(release) curve -- the only thing detection
and timing come from -- with genuine gaps left as gaps. A window that straddles a scene
cut is never evaluated, so there are stretches with no curve at all; interpolating across
them would draw a response the model never produced.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

RELEASE = (255, 120, 255)
MADE = (80, 230, 80)
MISSED = (60, 60, 245)
CUT = (140, 140, 140)
BALL = (0, 255, 0)
ABOVE = (120, 255, 120)


def render_analysis(path: Path, ctx, ball_by_frame: Sequence, events: Sequence,
                    scene_cuts: Sequence[int], plan, probs, threshold: float,
                    hold_sec: float = 2.0) -> None:
    """Render from an in-memory `VideoContext`. Use `render_streaming` for long videos."""
    samples = sorted((int(c), float(p)) for (c, _a), p in zip(plan, probs))
    _render(path, iter(ctx.frames), len(ctx.frames), ctx.fps, ball_by_frame, events,
            scene_cuts, samples, threshold, hold_sec)


def render_streaming(path: Path, video: Path, total: int, fps: float, ball_by_frame,
                     events: Sequence, scene_cuts: Sequence[int], samples,
                     threshold: float, hold_sec: float = 2.0, start: int = 0) -> None:
    """Render without holding the video in memory.

    The annotation pass only ever touches frames in order, so it can stream: a full game
    is 104 GB decoded but O(1) here. This is what makes `--render` possible on anything
    longer than a highlight -- the in-memory path exists only because the analysis stages
    genuinely need random access, and rendering does not.
    """
    import cv2

    capture = cv2.VideoCapture(str(video))

    def frames():
        index = 0
        while index < start + total:
            ok, frame = capture.read()
            if not ok:
                break
            if index >= start:
                yield frame
            index += 1
        capture.release()

    _render(path, frames(), total, fps, ball_by_frame, events, scene_cuts, samples,
            threshold, hold_sec)


def _render(path, frame_iter, total: int, fps: float, ball_by_frame, events: Sequence,
            scene_cuts: Sequence[int], samples, threshold: float, hold_sec: float) -> None:
    import cv2

    first = next(frame_iter)
    height, width = first.shape[:2]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    strip_y, strip_h = height - 190, 165
    hold = int(hold_sec * fps)

    gaps = [b - a for (a, _), (b, _) in zip(samples, samples[1:])]
    max_join = max(4, 2 * int(np.median(gaps))) if gaps else 4
    # nearest-sample lookup by binary search rather than a linear scan per frame: at
    # 5535 samples over 16685 frames the naive version is 92M comparisons
    sample_frames = np.array([f for f, _p in samples]) if samples else np.array([])
    sample_probs = np.array([p for _f, p in samples]) if samples else np.array([])

    def nearest_prob(index: int):
        if not len(sample_frames):
            return None
        pos = int(np.clip(np.searchsorted(sample_frames, index), 0, len(sample_frames) - 1))
        if pos and abs(sample_frames[pos - 1] - index) < abs(sample_frames[pos] - index):
            pos -= 1
        return float(sample_probs[pos])

    import itertools

    for i, frame in enumerate(itertools.chain([first], frame_iter)):
        canvas = frame.copy()

        detection = ball_by_frame[i] if i < len(ball_by_frame) else None
        if detection is not None:
            cx, cy = (int(v) for v in detection.center)
            cv2.circle(canvas, (cx, cy), 28, BALL, 2)

        for event in events:
            release, outcome = event.release, event.outcome
            colour = MADE if (outcome is not None and outcome.made) else MISSED
            if 0 <= i - release.frame < hold:
                cv2.rectangle(canvas, (0, 0), (width - 1, height - 1), RELEASE, 6)
                cv2.putText(canvas, f"RELEASE  frame {release.frame}  p={release.probability:.2f}",
                            (60, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.1, RELEASE, 3)
            if outcome is not None and 0 <= i - outcome.resolution_frame < hold:
                cv2.rectangle(canvas, (0, 0), (width - 1, height - 1), colour, 10)
                text = f"{'MADE' if outcome.made else 'MISSED'}   p={outcome.probability:.2f}"
                (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 2.0, 5)
                cv2.rectangle(canvas, (52, 240 - th - 14), (60 + tw + 12, 240 + base + 12),
                              (0, 0, 0), -1)
                cv2.putText(canvas, text, (60, 240), cv2.FONT_HERSHEY_SIMPLEX, 2.0, colour, 5)
                note = f"released {outcome.resolution_time - release.time:.2f}s earlier"
                if not outcome.timing_reliable:
                    note += "   [timing contaminated]"
                cv2.putText(canvas, note, (62, 290), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)

        # ---- the curve -----------------------------------------------------------
        cv2.rectangle(canvas, (0, strip_y - 4), (width, height), (0, 0, 0), -1)
        for frac, label in ((0.0, "0"), (0.5, "0.5"), (1.0, "1")):
            y = int(strip_y + strip_h * (1 - frac))
            cv2.line(canvas, (34, y), (width, y), (55, 55, 55), 1)
            cv2.putText(canvas, label, (6, y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                        (150, 150, 150), 1)
        for cut in scene_cuts:
            x = int(cut * width / total)
            cv2.line(canvas, (x, strip_y), (x, height), CUT, 1)
        ty = int(strip_y + strip_h * (1 - threshold))
        cv2.line(canvas, (34, ty), (width, ty), (0, 170, 255), 1)

        for (f0, p0), (f1, p1) in zip(samples, samples[1:]):
            if f1 - f0 > max_join:      # a real gap: no window fits inside a segment here
                continue
            above = p0 >= threshold and p1 >= threshold
            cv2.line(canvas, (int(f0 * width / total), int(strip_y + strip_h * (1 - p0))),
                     (int(f1 * width / total), int(strip_y + strip_h * (1 - p1))),
                     ABOVE if above else (235, 235, 235), 3 if above else 2)

        for event in events:
            release, outcome = event.release, event.outcome
            x = int(release.frame * width / total)
            cv2.line(canvas, (x, strip_y), (x, strip_y + 24), RELEASE, 2)
            if outcome is not None:
                colour = MADE if outcome.made else MISSED
                rx = int(outcome.resolution_frame * width / total)
                cv2.line(canvas, (rx, strip_y), (rx, height), colour, 2)
                cv2.drawMarker(canvas, (rx, strip_y + 10), colour,
                               cv2.MARKER_TRIANGLE_DOWN, 12, 2)
        cv2.line(canvas, (int(i * width / total), strip_y),
                 (int(i * width / total), height), (255, 255, 255), 1)

        cv2.rectangle(canvas, (0, 0), (width, 60), (0, 0, 0), -1)
        value = nearest_prob(i)
        shown = "n/a" if value is None else f"{value:.2f}"
        resolved = sum(1 for e in events
                       if e.outcome is not None and e.outcome.resolution_frame <= i)
        made = sum(1 for e in events
                   if e.outcome is not None and e.outcome.made and e.outcome.resolution_frame <= i)
        cv2.putText(canvas, f"t={i / fps:6.2f}s  frame {i}  P(release)={shown}   "
                            f"resolved {resolved}  made {made}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
        for j, (text, colour) in enumerate([("release", RELEASE), ("made", MADE),
                                            ("missed", MISSED), ("scene cut", CUT),
                                            ("ball", BALL)]):
            cv2.putText(canvas, text, (20 + j * 300, height - 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)
        writer.write(canvas)
    writer.release()
