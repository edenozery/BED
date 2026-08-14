"""Cached per-video stages: frames, ball detection, ball track, rim track, scene cuts.

Every event script in this repo re-derived the same four things from a video and cached
them under a directory whose name encoded the video and frame range. That convention was
duplicated across `scripts/locate_shots.py`, `release_detect.py`, `shot_outcomes.py`,
`masked_scan_video.py` and others, and two of them hardcoded a specific finals2025 cache
path -- so they could not run on any other video at all. This module is that convention,
written once.

Caching is by content-free key (`video stem`, frame range, detector confidence), not by
mtime: the artefacts are expensive (ball detection over 2000 frames is minutes) and are
routinely reused across many analysis runs. Pass `refresh=True` to recompute.

Stages are plain functions returning data. Nothing here knows about shots -- that lives in
`bed.pipeline.events`.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

DEFAULT_CACHE_ROOT = Path("outputs/cache")
#: The hoop moves only as the camera pans, so probing every Nth frame and looking up the
#: nearest probe is equivalent to per-frame detection and ~5x cheaper.
DEFAULT_RIM_STRIDE = 5
DEFAULT_CONF = 0.1


def cache_key(video: Path, start: int, end: Optional[int], conf: float) -> str:
    """Directory name for one (video, range, confidence) combination.

    Matches the convention `scripts/locate_shots.py` established, so caches built by the
    old scripts are picked up by the new pipeline rather than silently recomputed.
    """
    return f"{Path(video).stem}_{start}-{end}_c{conf}"


#: Frames of context a chunk must carry on each side so an event near its boundary is
#: analyzed with the same information it would have mid-chunk. The binding constraint is
#: the made/missed model: its window starts 5.2 s BEFORE the release, and it searches 4 s
#: forward plus ~1.8 s to place the label window. 8 s each way covers both with margin.
CHUNK_OVERLAP_SEC = 8.0


def video_info(video: Path):
    """(frame_count, fps, width, height) without decoding the whole file."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        return (int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 30.0,
                int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    finally:
        cap.release()


def frames_per_gb(width: int, height: int) -> int:
    return max(1, int(1e9 / (width * height * 3)))


def plan_chunks(start: int, end: int, chunk_frames: int, overlap: int):
    """Split `[start, end)` into `(load_start, load_end, core_start, core_end)` chunks.

    Each chunk is *loaded* with `overlap` frames of context on both sides but only *owns*
    events inside its core range, so an event is reported exactly once and always by a
    chunk that had full context around it. The first and last chunks own out to the ends,
    where no more context exists to be had.
    """
    if end - start <= chunk_frames:
        return [(start, end, start, end)]
    core = chunk_frames - 2 * overlap
    if core <= 0:
        raise ValueError(f"chunk_frames={chunk_frames} too small for overlap={overlap}")
    chunks = []
    core_start = start
    while core_start < end:
        core_end = min(core_start + core, end)
        load_start = max(start, core_start - overlap)
        load_end = min(end, core_end + overlap)
        chunks.append((load_start, load_end,
                       start if not chunks else core_start,
                       end if core_end >= end else core_end))
        if core_end >= end:
            break
        core_start = core_end
    return chunks


@dataclass
class VideoContext:
    """A video plus everything the event stages need from it, resolved lazily."""

    video: Path
    cache: Path
    fps: float
    frames: List[np.ndarray]
    start: int = 0

    def __len__(self) -> int:
        return len(self.frames)


def load_frames(video: Path, start: int = 0, end: Optional[int] = None,
                cache_root: Path = DEFAULT_CACHE_ROOT, conf: float = DEFAULT_CONF) -> VideoContext:
    """Decode `[start, end)` into memory and prepare the cache directory.

    Frames are held in RAM because every downstream stage crops from them repeatedly and
    re-decoding per stage dominated runtime. That caps how much video one context can
    cover: at 1920x1080 a frame is 6.2 MB, so a full 16685-frame game would need 104 GB.
    `bed analyze` therefore splits long videos into overlapping chunks (see
    `plan_chunks`); this function is the per-chunk loader, not a whole-game loader.
    """
    from bed.common.video_io import VideoReader

    frames: List[np.ndarray] = []
    with VideoReader(video) as reader:
        fps = reader.fps
        for index, frame in enumerate(reader.frames()):
            if end is not None and index >= end:
                break
            if index >= start:
                frames.append(frame)
    cache = Path(cache_root) / cache_key(video, start, end, conf)
    cache.mkdir(parents=True, exist_ok=True)
    return VideoContext(video=Path(video), cache=cache, fps=fps, frames=frames, start=start)


def ball_detections(ctx: VideoContext, conf: float = DEFAULT_CONF, refresh: bool = False):
    """Every candidate ball box per frame (not yet resolved to one per frame)."""
    from bed.common.detections import read_jsonl, write_jsonl
    from bed.detection.ball import BallDetector

    path = ctx.cache / "ball_raw.jsonl"
    if path.exists() and not refresh:
        return read_jsonl(path)

    detector = BallDetector(conf_threshold=conf)
    raw = []
    for i, frame in enumerate(ctx.frames):
        raw.extend(detector.detect(frame, frame_idx=i))
    write_jsonl(raw, path)
    return raw


def ball_track(ctx: VideoContext, conf: float = DEFAULT_CONF, strategy: str = "raw",
               fill: str = "samurai", max_gap: int = 25, refresh: bool = False):
    """One ball position per frame, or None where the ball is genuinely unresolved.

    Defaults are the measured best (0.951 accuracy on hand-labelled frames): no
    frame-to-frame association, SAMURAI to bridge gaps. See CLAUDE.md "Ball tracking".
    """
    from bed.common.detections import read_jsonl, write_jsonl
    from bed.tracking.pipeline import resolve_ball_track

    path = ctx.cache / "ball_track.jsonl"
    if path.exists() and not refresh:
        return read_jsonl(path)

    raw = ball_detections(ctx, conf=conf, refresh=refresh)
    max_frame = max((d.frame for d in raw), default=0)
    by_frame: List[List] = [[] for _ in range(max(max_frame + 1, len(ctx.frames)))]
    for d in raw:
        by_frame[d.frame].append(d)
    resolved = resolve_ball_track(by_frame, video_path=str(ctx.video), strategy=strategy,
                                  fill=fill, max_gap=max_gap)
    track = [d for d in resolved if d is not None]
    write_jsonl(track, path)
    return track


def ball_by_frame(ctx: VideoContext, **kwargs) -> List[Optional[object]]:
    """`ball_track` as a dense list indexed by frame, which is what croppers want."""
    dense: List[Optional[object]] = [None] * len(ctx.frames)
    for det in ball_track(ctx, **kwargs):
        if 0 <= det.frame < len(dense):
            dense[det.frame] = det
    return dense


def player_detections(ctx: VideoContext, refresh: bool = False):
    """Every player box per frame.

    Not consumed by shot detection or made/missed -- it exists for possession tracking,
    which needs to know which player the ball belongs to. Cached alongside the ball so a
    possession pass costs no re-detection.
    """
    from bed.common.detections import read_jsonl, write_jsonl
    from bed.detection.player import PlayerDetector

    path = ctx.cache / "players.jsonl"
    if path.exists() and not refresh:
        return read_jsonl(path)

    detector = PlayerDetector()
    found = []
    for i, frame in enumerate(ctx.frames):
        found.extend(detector.detect_players(frame, frame_idx=i))
    write_jsonl(found, path)
    return found


def players_by_frame(ctx: VideoContext, refresh: bool = False) -> List[List]:
    """`player_detections` grouped per frame, which is what the possession trackers take."""
    grouped: List[List] = [[] for _ in range(len(ctx.frames))]
    for det in player_detections(ctx, refresh=refresh):
        if 0 <= det.frame < len(grouped):
            grouped[det.frame].append(det)
    return grouped


def rim_positions(ctx: VideoContext, stride: int = DEFAULT_RIM_STRIDE,
                  refresh: bool = False) -> Dict[int, Sequence[float]]:
    """Rim centre at every `stride`-th frame.

    Deliberately NOT collapsed to one position for the whole video the way
    `build_hoop_features._pick_hoop` does -- that assumes a static camera, while broadcast
    footage pans between two baskets (median 176 px per clip, p90 491).
    """
    path = ctx.cache / f"rim_s{stride}.json"
    if path.exists() and not refresh:
        return {int(k): v for k, v in json.loads(path.read_text()).items()}

    from bed.common.registry import ModelRegistry
    from bed.data_prep.build_hoop_features import _resolve_rim_class_ids
    from bed.detection.yolo_backend import TiledYoloDetector

    entry = ModelRegistry().get("detection", "rim_detector")
    detector = TiledYoloDetector(weights=str(entry.path), tiled=False)
    rim_classes = _resolve_rim_class_ids(detector)

    found: Dict[int, Sequence[float]] = {}
    for i, frame in enumerate(ctx.frames):
        if i % stride:
            continue
        hits = [d for d in detector.detect(frame, frame_idx=i) if d.cls in rim_classes]
        if hits:
            best = max(hits, key=lambda d: d.conf)
            found[i] = [best.center[0], best.center[1]]
    path.write_text(json.dumps(found))
    return found


def rim_track(ctx: VideoContext, stride: int = DEFAULT_RIM_STRIDE, refresh: bool = False):
    """Cleaned per-frame rim track, ready for cropping."""
    from bed.shot_classification.outcome import rim_track_from_sparse

    return rim_track_from_sparse(rim_positions(ctx, stride=stride, refresh=refresh),
                                 len(ctx.frames))


def scene_cuts(ctx: VideoContext, refresh: bool = False) -> List[int]:
    """Frame indices where a new camera shot begins.

    Uses the histogram+SSIM fusion in `bed.common.scene_cuts`. A histogram alone fires on
    camera flashes, which correlate with releases because photographers shoot when a
    player does -- that produced a confident, entirely wrong finding once already.
    """
    from bed.common.scene_cuts import detect_scene_cuts

    path = ctx.cache / "scene_cuts.json"
    if path.exists() and not refresh:
        return sorted(json.loads(path.read_text()))

    cuts = detect_scene_cuts(ctx.video, start_frame=ctx.start, max_frames=len(ctx.frames))
    path.write_text(json.dumps(cuts))
    return sorted(cuts)
