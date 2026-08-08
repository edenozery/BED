"""Pre-render ball-centered crop clips for the video-based shot classifiers.

Writes each source clip as a small mp4 cropped around the tracked ball, so ViT and
SlowFast train on 224x224 clips instead of decoding 1280x720 every epoch. On a
3441-clip dataset that is the difference between ~30 minutes and ~4 minutes per
epoch, which is what makes end-to-end SlowFast training feasible at all.

**Crop size is 560px, not the 360px used for the ResNet-LSTM embeddings.** The point
is to keep the *shooter* in frame, not just the ball. Measured on this footage:
players are ~162px tall (p90 191) and the ball sits a median 94px from the nearest
player's centre, but p90 is 275px -- and the worst case is precisely the moment of
interest, because a shot sends the ball away from the shooter toward the hoop. A
360px crop (+/-180px) loses the shooter during the release; 560px (+/-280px) covers
the p90 separation, so the shooting motion stays visible through the release.

The trade is resolution: at 560 -> 224 the ball is ~13px rather than ~20px. Both
architectures can still see it, and the shooter's body mechanics -- the actual
signal here -- are far larger than the ball.

Frames with no tracked ball fall back to the last known position, then to the frame
centre. Holding the last position is deliberate: a crop that snaps to the frame
centre mid-clip produces a jarring translation that a motion-sensitive model like
SlowFast would read as movement that never happened.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from bed.common.detections import Detection, read_jsonl

logger = logging.getLogger(__name__)

VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv")
DEFAULT_CROP_PX = 560
DEFAULT_OUT_PX = 224


def crop_around(frame: np.ndarray, centre: Tuple[float, float], crop_px: int, out_px: int) -> np.ndarray:
    """Square crop of `crop_px` centred on `centre`, resized to `out_px`.

    Pads with black rather than shifting the window when the crop runs off the edge,
    so the ball stays at the centre of the output. Shifting instead would move the
    subject around the frame near the sidelines, which is exactly the spurious
    motion a video model would latch onto.
    """
    import cv2

    height, width = frame.shape[:2]
    half = crop_px // 2
    cx, cy = int(round(centre[0])), int(round(centre[1]))

    left, top = cx - half, cy - half
    right, bottom = cx + half, cy + half

    pad_left, pad_top = max(0, -left), max(0, -top)
    pad_right, pad_bottom = max(0, right - width), max(0, bottom - height)
    left, top = max(0, left), max(0, top)
    right, bottom = min(width, right), min(height, bottom)

    patch = frame[top:bottom, left:right]
    if pad_left or pad_top or pad_right or pad_bottom:
        patch = cv2.copyMakeBorder(patch, pad_top, pad_bottom, pad_left, pad_right,
                                   cv2.BORDER_CONSTANT, value=(0, 0, 0))
    if patch.size == 0:
        patch = np.zeros((crop_px, crop_px, 3), dtype=np.uint8)
    return cv2.resize(patch, (out_px, out_px), interpolation=cv2.INTER_AREA)


def render_crop_clips(
    tracks_root: Path,
    clips_root: Path,
    out_root: Path,
    crop_px: int = DEFAULT_CROP_PX,
    out_px: int = DEFAULT_OUT_PX,
    frame_stride: Optional[int] = None,
    limit: Optional[int] = None,
) -> Dict[str, int]:
    """Render every clip as a ball-centered crop video under `out_root/<class>/`.

    Output layout matches what `bed.data_prep.rim_centric.discover_labeled_clips`
    expects, so the existing video trainers can consume it unchanged.
    """
    import cv2

    from bed.data_prep.clip_stages import read_manifest

    tracks_root, out_root = Path(tracks_root), Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    manifest = read_manifest(tracks_root)
    if frame_stride is None:
        frame_stride = manifest.get("frame_stride", 2)

    rows = (tracks_root / "labels.csv").read_text().splitlines()[1:]
    if limit:
        seen: Dict[str, int] = {}
        kept = []
        for row in rows:
            d = row.split(",")[0]
            seen[d] = seen.get(d, 0) + 1
            if seen[d] <= limit:
                kept.append(row)
        rows = kept

    written = skipped = failed = 0
    no_track_frames = total_frames = 0
    started = time.time()

    for position, row in enumerate(rows, 1):
        dirname, stem, _label = row.split(",")
        dst = out_root / dirname / f"{stem}.mp4"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            skipped += 1
            continue

        try:
            track_path = tracks_root / dirname / f"{stem}.jsonl"
            positions: Dict[int, Detection] = (
                {d.frame: d for d in read_jsonl(track_path)} if track_path.exists() else {}
            )
            source = next((p for p in (Path(clips_root) / dirname).glob(f"{stem}.*")
                           if p.suffix.lower() in VIDEO_SUFFIXES), None)
            if source is None:
                failed += 1
                continue

            capture = cv2.VideoCapture(str(source))
            fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
            writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"),
                                     fps / max(frame_stride, 1), (out_px, out_px))

            last_centre: Optional[Tuple[float, float]] = None
            idx = sampled = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if idx % frame_stride == 0:
                    det = positions.get(sampled)
                    if det is not None:
                        last_centre = det.center
                    else:
                        no_track_frames += 1
                    centre = last_centre or (frame.shape[1] / 2, frame.shape[0] / 2)
                    writer.write(crop_around(frame, centre, crop_px, out_px))
                    total_frames += 1
                    sampled += 1
                idx += 1
            capture.release()
            writer.release()
            written += 1
        except Exception as exc:  # noqa: BLE001 - one bad clip must not kill the run
            logger.warning("crop failed on %s/%s: %s", dirname, stem, exc)
            failed += 1

        if position % 200 == 0:
            logger.info("  %d/%d | %.2fs/clip", position, len(rows),
                        (time.time() - started) / max(written, 1))

    (out_root / "labels.csv").write_text((tracks_root / "labels.csv").read_text())
    import json

    (out_root / "manifest.json").write_text(json.dumps({
        "stage": "crop_clips", "crop_px": crop_px, "out_px": out_px,
        "frame_stride": frame_stride,
        **{k: v for k, v in manifest.items() if k != "stage"},
    }, indent=2))

    if total_frames:
        logger.info("frames with no tracked ball (held last position): %d/%d (%.1f%%)",
                    no_track_frames, total_frames, 100 * no_track_frames / total_frames)
    logger.info("crop done in %.1f min: %d written, %d cached, %d failed",
                (time.time() - started) / 60, written, skipped, failed)
    return {"written": written, "skipped": skipped, "failed": failed}
