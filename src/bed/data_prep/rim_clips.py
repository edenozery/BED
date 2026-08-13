"""Render rim-centered crop clips for the made/missed task.

Made-vs-missed is decided by a brief ball-rim interaction, so the model should be looking
at the hoop, not at the shooter. The inherited ball-centered 560 px crops
(`bed.data_prep.crop_clips`) were sized to keep the *shooter* in frame for shot/no-shot --
a different question -- and CLAUDE.md records that ball position barely mattered there
because the ball filled 0.8% of that crop.

Two variants are produced, differing only in their temporal extent, so the spatial and
temporal factors can be separated:

* ``full``    -- the whole clip, rim-centered.
* ``aligned`` -- +/-`window_sec` around the rim arrival, rim-centered.

`crop_px=320` at 1280x720 puts the ~36 px rim across ~11% of the crop and keeps the net,
backboard and the ball's approach in frame; downscaled to 224 the rim is ~25 px and the
ball ~14 px. Tighter loses long rim-outs, wider shrinks the detail the task depends on.
Chosen by looking at rendered crops at 256/360/480/640 rather than by argument.

Crop centres come from `bed.data_prep.rim_boxes`, which tracks the rim per frame and
cleans it -- the camera pans a median of 176 px per clip, so a single held centre is wrong
on the moving-camera tail, while a raw per-frame box injects detector jitter into the clip.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from bed.data_prep.crop_clips import crop_around
from bed.data_prep.rim_boxes import load_rim_track

DEFAULT_CROP_PX = 320
DEFAULT_OUT_PX = 224
#: Half-width of the aligned window, in seconds either side of the rim arrival.
DEFAULT_WINDOW_SEC = 0.5
#: Source clips are 60 fps; rendering every 2nd frame gives 30 fps output, matching
#: `data/processed/crop_clips` so the control and the rim variants stay comparable.
DEFAULT_FRAME_STRIDE = 2


def _frame_range(
    arrival_frame: Optional[int],
    num_frames: int,
    fps: float,
    window_sec: Optional[float],
    tail_from_sec: Optional[float] = None,
    min_tail_sec: float = 1.0,
) -> Tuple[int, int]:
    """Half-open [start, end) source-frame range to render.

    `tail_from_sec` takes everything from `arrival + tail_from_sec` to the end of the
    clip. That is the configuration the frozen-tier sweep selected: made-vs-missed is
    decided by what happens *after* the ball reaches the rim -- through the net, or
    bouncing away -- so the approach is mostly noise and the tail is the signal. A
    window centred on the arrival scored 0.582 against 0.744 for the tail.
    """
    if arrival_frame is not None and tail_from_sec is not None:
        # Guarantee a minimum tail. Median arrival is 3.43 s in a ~5.2 s clip, so for
        # late arrivals the tail is only a few frames; without this, 228 of 2001 clips
        # (11%) rendered too short to use and were dropped -- which would bias the set
        # and make this arm non-comparable with the others. Backing the start off
        # earlier keeps every clip at the cost of some pre-arrival footage.
        minimum = int(round(min_tail_sec * fps))
        start = int(arrival_frame + tail_from_sec * fps)
        start = max(0, min(start, num_frames - minimum))
        return start, num_frames
    if window_sec is None or arrival_frame is None:
        return 0, num_frames
    half = int(round(window_sec * fps))
    start = max(0, arrival_frame - half)
    end = min(num_frames, arrival_frame + half + 1)
    if end - start < 2:  # degenerate; fall back to the whole clip
        return 0, num_frames
    return start, end


def render_rim_clips(
    clips_root: Path,
    boxes_root: Path,
    out_root: Path,
    arrivals: Optional[Dict[str, dict]] = None,
    class_dirs: Sequence[Tuple[str, int]] = (("shot_made", 1), ("shot_missed", 0)),
    crop_px: int = DEFAULT_CROP_PX,
    out_px: int = DEFAULT_OUT_PX,
    window_sec: Optional[float] = None,
    tail_from_sec: Optional[float] = None,
    min_tail_sec: float = 1.0,
    frame_stride: int = DEFAULT_FRAME_STRIDE,
    limit: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, int]:
    """Render rim-centered clips into `out_root/<made|missed>/<stem>.mp4`.

    `window_sec=None` renders the whole clip; a value renders that many seconds either
    side of the arrival in `arrivals` (keyed `"<class_dir>/<stem>"`).

    Output class directories are named `made`/`missed` so
    `bed.data_prep.rim_centric.discover_labeled_clips` finds them with its default
    `class_dirs`. Resumable: existing outputs are skipped.
    """
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    stats = {"written": 0, "skipped": 0, "failed": 0, "no_rim": 0}
    label_rows = ["class_dir,clip,label"]

    for class_dir, label in class_dirs:
        source_dir = Path(clips_root) / class_dir
        if not source_dir.exists():
            continue
        out_name = "made" if label == 1 else "missed"
        (out_root / out_name).mkdir(parents=True, exist_ok=True)

        clips = sorted(p for p in source_dir.iterdir() if p.suffix.lower() == ".mp4")
        if limit:
            clips = clips[:limit]

        for n, clip in enumerate(clips, 1):
            label_rows.append(f"{out_name},{clip.stem},{label}")
            destination = out_root / out_name / f"{clip.stem}.mp4"
            if destination.exists():
                stats["skipped"] += 1
                continue

            rim = load_rim_track(boxes_root, class_dir, clip.stem)
            if rim is None:
                stats["no_rim"] += 1
                continue

            try:
                written = _render_one(clip, destination, rim, arrivals,
                                      f"{class_dir}/{clip.stem}", crop_px, out_px,
                                      window_sec, frame_stride, tail_from_sec, min_tail_sec)
            except Exception:  # a single unreadable clip must not kill a 2000-clip run
                written = False
            stats["written" if written else "failed"] += 1

            if verbose and n % 250 == 0:
                print(f"    {class_dir}: {n}/{len(clips)}", flush=True)

    (out_root / "labels.csv").write_text("\n".join(label_rows) + "\n")
    (out_root / "manifest.json").write_text(json.dumps({
        "stage": "rim_clips",
        "crop_px": crop_px,
        "out_px": out_px,
        "window_sec": window_sec,
        "tail_from_sec": tail_from_sec,
        "frame_stride": frame_stride,
        "variant": "tail" if tail_from_sec is not None else ("aligned" if window_sec is not None else "full"),
    }, indent=1))
    return stats


def _render_one(
    clip: Path,
    destination: Path,
    rim,
    arrivals: Optional[Dict[str, dict]],
    key: str,
    crop_px: int,
    out_px: int,
    window_sec: Optional[float],
    frame_stride: int,
    tail_from_sec: Optional[float] = None,
    min_tail_sec: float = 1.0,
) -> bool:
    capture = cv2.VideoCapture(str(clip))
    if not capture.isOpened():
        return False
    fps = capture.get(cv2.CAP_PROP_FPS) or 60.0
    num_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or len(rim.centres)

    arrival = None
    if arrivals is not None and key in arrivals:
        arrival = int(arrivals[key]["arrival_frame"])
    start, end = _frame_range(arrival, num_frames, fps, window_sec, tail_from_sec, min_tail_sec)

    writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps / frame_stride, (out_px, out_px))
    index = 0
    written = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok or index >= end:
                break
            if index >= start and (index - start) % frame_stride == 0:
                writer.write(crop_around(frame, rim.at(index), crop_px, out_px))
                written += 1
            index += 1
    finally:
        capture.release()
        writer.release()

    if written < 2:
        destination.unlink(missing_ok=True)
        return False
    return True


def copy_labels(src_root: Path, dst_root: Path) -> None:
    """Propagate labels.csv, matching how the other data_prep stages hand off."""
    source = Path(src_root) / "labels.csv"
    if source.exists():
        shutil.copy(source, Path(dst_root) / "labels.csv")
