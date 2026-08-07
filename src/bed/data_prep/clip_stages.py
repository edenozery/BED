"""Three independently-cached stages: detect -> track -> embed.

The first version of the embedding builder ran detection and immediately threw the
detections away, keeping only 512-D vectors. Detection is ~80% of the cost, so every
change to tracking or cropping meant re-detecting all 3441 clips from scratch --
6.4 hours to alter a crop parameter.

Splitting the stages means each is cached on disk and re-runnable alone:

    stage 1  detect   raw YOLO candidates per frame      ~6.2h   (run once)
    stage 2  track    raw + SAMURAI -> one ball per frame ~0.5h   (cheap to redo)
    stage 3  embed    crops -> ResNet embeddings          ~1.5h   (cheap to redo)

Stage 2 reads stage 1's JSONL instead of the video, so changing tracking strategy or
gap policy costs minutes rather than hours. Stage 3 needs pixels again (it crops
frames) but takes ball positions from stage 2, so improved tracking flows into the
crops without re-detecting.

Every stage skips clips it has already written, so an interrupted run resumes.
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from bed.common.detections import Detection, read_jsonl, write_jsonl

logger = logging.getLogger(__name__)

VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv")
DEFAULT_CLASS_DIRS = (("no_shot", 0), ("shot", 1))


def _clips_in(root: Path, dirname: str, limit: Optional[int]) -> List[Path]:
    directory = Path(root) / dirname
    if not directory.is_dir():
        logger.warning("missing class directory %s", directory)
        return []
    clips = sorted(p for p in directory.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES)
    return clips[:limit] if limit else clips


def _limited_rows(root: Path, limit: Optional[int]) -> List[str]:
    """Rows of labels.csv, capped at `limit` PER CLASS so the flag means the same
    thing in every stage -- capping the flat list would silently take only the first
    class."""
    rows = (Path(root) / "labels.csv").read_text().splitlines()[1:]
    if not limit:
        return rows
    seen: Dict[str, int] = {}
    kept = []
    for row in rows:
        dirname = row.split(",")[0]
        seen[dirname] = seen.get(dirname, 0) + 1
        if seen[dirname] <= limit:
            kept.append(row)
    return kept


def _write_manifest(out_root: Path, **fields) -> None:
    """Record the settings a stage ran with, so later stages can't silently disagree
    (e.g. embedding at frame_stride 1 over detections sampled at stride 2)."""
    (Path(out_root) / "manifest.json").write_text(json.dumps(fields, indent=2))


def read_manifest(root: Path) -> dict:
    path = Path(root) / "manifest.json"
    return json.loads(path.read_text()) if path.exists() else {}


# ---------------------------------------------------------------------------
# stage 1: detect
# ---------------------------------------------------------------------------


def detect_clips(
    clips_root: Path,
    out_root: Path,
    class_dirs: Sequence[Tuple[str, int]] = DEFAULT_CLASS_DIRS,
    frame_stride: int = 2,
    conf: float = 0.10,
    limit: Optional[int] = None,
) -> Dict[str, int]:
    """Run the ball detector over every clip, saving ALL candidates per frame.

    All candidates, not just the best one, because tracking's whole job is choosing
    among them -- storing only the argmax would bake in the `raw` strategy and make
    stage 2 unable to try anything else.
    """
    import cv2

    from bed.detection.ball import BallDetector

    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    detector = BallDetector(conf_threshold=conf)

    written = skipped = failed = 0
    index: List[Tuple[str, str, int]] = []
    started = time.time()

    for dirname, label in class_dirs:
        (out_root / dirname).mkdir(parents=True, exist_ok=True)
        clips = _clips_in(clips_root, dirname, limit)
        logger.info("%s: %d clips", dirname, len(clips))

        for position, clip in enumerate(clips, 1):
            out_path = out_root / dirname / f"{clip.stem}.jsonl"
            index.append((dirname, clip.stem, label))
            if out_path.exists():
                skipped += 1
                continue
            try:
                detections: List[Detection] = []
                capture = cv2.VideoCapture(str(clip))
                idx = sampled = 0
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    if idx % frame_stride == 0:
                        for d in detector.detect(frame, frame_idx=sampled):
                            detections.append(d)
                        sampled += 1
                    idx += 1
                capture.release()
                write_jsonl(detections, out_path)
                # an empty file is a valid result (detector found nothing anywhere);
                # its existence is what makes the run resumable
                out_path.touch()
                written += 1
            except Exception as exc:  # noqa: BLE001 - one bad clip must not kill the run
                logger.warning("detect failed on %s: %s", clip.name, exc)
                failed += 1

            if position % 100 == 0:
                logger.info("  %s %d/%d | %.1fs/clip", dirname, position, len(clips),
                            (time.time() - started) / max(written, 1))

    with open(out_root / "labels.csv", "w") as f:
        f.write("class_dir,clip,label\n")
        for dirname, stem, label in index:
            f.write(f"{dirname},{stem},{label}\n")
    _write_manifest(out_root, stage="detect", frame_stride=frame_stride, conf=conf)

    logger.info("detect done in %.1f min: %d written, %d cached, %d failed",
                (time.time() - started) / 60, written, skipped, failed)
    return {"written": written, "skipped": skipped, "failed": failed}


# ---------------------------------------------------------------------------
# stage 2: track
# ---------------------------------------------------------------------------


def track_clips(
    detections_root: Path,
    clips_root: Path,
    out_root: Path,
    strategy: Optional[str] = None,
    fill: Optional[str] = None,
    max_gap: Optional[int] = None,
    limit: Optional[int] = None,
) -> Dict[str, int]:
    """Resolve one ball position per frame from stage 1's detections.

    Reads detections from disk rather than the video, so re-running with a different
    strategy costs minutes. `clips_root` is still needed because SAMURAI bridging
    works on pixels -- but only for gaps long enough to warrant it.
    """
    from bed.tracking.pipeline import (
        DEFAULT_FILL, DEFAULT_MAX_GAP, DEFAULT_STRATEGY, resolve_ball_track,
    )

    strategy = strategy or DEFAULT_STRATEGY
    fill = fill or DEFAULT_FILL
    max_gap = DEFAULT_MAX_GAP if max_gap is None else max_gap

    detections_root, out_root = Path(detections_root), Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    samurai = None
    if fill == "samurai":
        try:
            from bed.possession.samurai_backend import SamuraiTracker

            samurai = SamuraiTracker()  # built once, reused across every clip
        except Exception as exc:  # noqa: BLE001
            logger.warning("SAMURAI unavailable (%s); falling back to interpolation", exc)
            fill = "interp"

    written = skipped = failed = 0
    started = time.time()
    rows = _limited_rows(detections_root, limit)

    for position, row in enumerate(rows, 1):
        dirname, stem, _label = row.split(",")
        src = detections_root / dirname / f"{stem}.jsonl"
        dst = out_root / dirname / f"{stem}.jsonl"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            skipped += 1
            continue
        if not src.exists():
            failed += 1
            continue

        try:
            flat = read_jsonl(src)
            n_frames = (max((d.frame for d in flat), default=-1)) + 1
            by_frame: List[List[Detection]] = [[] for _ in range(n_frames)]
            for d in flat:
                by_frame[d.frame].append(d)

            video = next((p for p in (Path(clips_root) / dirname).glob(f"{stem}.*")
                          if p.suffix.lower() in VIDEO_SUFFIXES), None)
            resolved = resolve_ball_track(
                by_frame, video_path=str(video) if video else None,
                strategy=strategy, fill=fill, max_gap=max_gap, samurai_tracker=samurai,
            )
            write_jsonl([d for d in resolved if d is not None], dst)
            dst.touch()
            written += 1
        except Exception as exc:  # noqa: BLE001
            logger.warning("track failed on %s/%s: %s", dirname, stem, exc)
            failed += 1

        if position % 200 == 0:
            logger.info("  %d/%d | %.2fs/clip", position, len(rows),
                        (time.time() - started) / max(written, 1))

    (out_root / "labels.csv").write_text((detections_root / "labels.csv").read_text())
    _write_manifest(out_root, stage="track", strategy=strategy, fill=fill, max_gap=max_gap,
                    **{k: v for k, v in read_manifest(detections_root).items() if k != "stage"})

    logger.info("track done in %.1f min: %d written, %d cached, %d failed",
                (time.time() - started) / 60, written, skipped, failed)
    return {"written": written, "skipped": skipped, "failed": failed}


# ---------------------------------------------------------------------------
# stage 3: embed
# ---------------------------------------------------------------------------


def embed_clips(
    tracks_root: Path,
    clips_root: Path,
    out_root: Path,
    target_frames: int = 150,
    batch_size: int = 32,
    limit: Optional[int] = None,
    device: Optional[str] = None,
) -> Dict[str, int]:
    """Crop around the tracked ball and cache a ResNet embedding per frame.

    Uses stage 2's positions, so gap-filled frames now get a crop centred on the
    ball rather than on the middle of the frame -- which is what the original
    builder did whenever the detector found nothing.
    """
    import cv2
    import torch

    from bed.common.config import resolve_device
    from bed.data_prep.build_embeddings import EMBEDDING_DIM, _frozen_resnet
    from bed.data_prep.embeddings import crop_ball_context, preprocess_crop, sample_to_length

    device = resolve_device(device)
    backbone = _frozen_resnet(device)
    tracks_root, out_root = Path(tracks_root), Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    manifest = read_manifest(tracks_root)
    frame_stride = manifest.get("frame_stride", 2)

    written = skipped = failed = 0
    started = time.time()
    rows = _limited_rows(tracks_root, limit)

    for position, row in enumerate(rows, 1):
        dirname, stem, _label = row.split(",")
        dst = out_root / dirname / f"{stem}.npy"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            skipped += 1
            continue

        try:
            track_path = tracks_root / dirname / f"{stem}.jsonl"
            positions = {d.frame: d for d in read_jsonl(track_path)} if track_path.exists() else {}
            video = next((p for p in (Path(clips_root) / dirname).glob(f"{stem}.*")
                          if p.suffix.lower() in VIDEO_SUFFIXES), None)
            if video is None:
                failed += 1
                continue

            crops = []
            capture = cv2.VideoCapture(str(video))
            idx = sampled = 0
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if idx % frame_stride == 0:
                    crops.append(preprocess_crop(crop_ball_context(frame, positions.get(sampled))))
                    sampled += 1
                idx += 1
            capture.release()
            if not crops:
                failed += 1
                continue

            vectors = []
            with torch.no_grad():
                for start in range(0, len(crops), batch_size):
                    batch = torch.stack(crops[start:start + batch_size]).to(device)
                    vectors.extend(backbone(batch).flatten(1).cpu().numpy().astype(np.float32))
            np.save(dst, sample_to_length(vectors, target_frames, dim=EMBEDDING_DIM))
            written += 1
        except Exception as exc:  # noqa: BLE001
            logger.warning("embed failed on %s/%s: %s", dirname, stem, exc)
            failed += 1

        if position % 100 == 0:
            logger.info("  %d/%d | %.2fs/clip", position, len(rows),
                        (time.time() - started) / max(written, 1))

    (out_root / "labels.csv").write_text((tracks_root / "labels.csv").read_text())
    _write_manifest(out_root, stage="embed", target_frames=target_frames,
                    **{k: v for k, v in read_manifest(tracks_root).items() if k != "stage"})

    logger.info("embed done in %.1f min: %d written, %d cached, %d failed",
                (time.time() - started) / 60, written, skipped, failed)
    return {"written": written, "skipped": skipped, "failed": failed}
