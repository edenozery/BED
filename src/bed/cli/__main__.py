"""`bed` CLI entrypoint."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional

import numpy as np
import typer

from bed.common.detections import Detection, load_detections, write_jsonl
from bed.common.video_io import VideoReader
from bed.detection.ball import BallDetector
from bed.tracking.factory import select_strategy

app = typer.Typer(help="BED: Basketball Event Detector")


@app.command()
def detect(
    video: Path = typer.Option(..., exists=True, help="Input video path"),
    output: Path = typer.Option(..., help="Output detections JSONL path"),
    conf: float = typer.Option(0.25, help="Confidence threshold"),
    max_frames: Optional[int] = typer.Option(None, help="Limit frames processed (for quick testing)"),
) -> None:
    """Run the ball detector over a video and write per-frame candidate detections to JSONL."""
    detector = BallDetector(conf_threshold=conf)
    all_detections: List[Detection] = []
    with VideoReader(video) as reader:
        for idx, frame in enumerate(reader.frames()):
            if max_frames is not None and idx >= max_frames:
                break
            all_detections.extend(detector.detect(frame, frame_idx=idx))
    write_jsonl(all_detections, output)
    typer.echo(f"Wrote {len(all_detections)} detections to {output}")


@app.command()
def track(
    detections: Path = typer.Option(..., exists=True, help="Input detections JSONL (or legacy text log)"),
    output: Path = typer.Option(..., help="Output resolved-track JSONL path"),
    strategy: str = typer.Option("raw", help="raw | bytetrack | offline_dp | windowed_dp"),
    fill: str = typer.Option("samurai", help="Gap filling: samurai | interp | none (samurai needs --video; "
                                             "falls back to interp when --video is absent)"),
    max_gap: int = typer.Option(25, help="Longest run of missing frames to fill"),
    video: Optional[Path] = typer.Option(None, help="Source video, required for --fill samurai"),
) -> None:
    """Resolve a single ball trajectory per frame from candidate detections.

    Defaults come from measurement against hand-labeled ground truth
    (data/ground_truth/finals2025.jsonl, scripts/eval_ball_tracking.py): `raw` (no
    frame-to-frame association at all) beat all three association strategies, and
    SAMURAI gap-bridging beat interpolation, 0.951 vs 0.919 accuracy. These match
    bed.tracking.pipeline's own defaults -- keep the two in sync.

    Known defect, unfixed: every fill mode invents a ball in all 23 genuinely-absent
    frames (false-positive rate 1.000). Gap-filling improves WHERE the ball is placed,
    never WHETHER one should be.
    """
    raw = load_detections(detections)
    if not raw:
        typer.echo("No detections found in input.")
        raise typer.Exit(code=1)

    max_frame = max(d.frame for d in raw)
    by_frame: List[List[Detection]] = [[] for _ in range(max_frame + 1)]
    for d in raw:
        by_frame[d.frame].append(d)

    from bed.tracking.pipeline import resolve_ball_track

    resolved = resolve_ball_track(by_frame, video_path=str(video) if video else None,
                                  strategy=strategy, fill=fill, max_gap=max_gap)
    resolved_detections = [d for d in resolved if d is not None]
    write_jsonl(resolved_detections, output)
    typer.echo(f"Resolved {len(resolved_detections)}/{len(by_frame)} frames "
               f"using '{strategy}' + {fill}-fill -> {output}")


@app.command("classify-shots")
def classify_shots(
    video: Path = typer.Option(..., exists=True, help="Input video path"),
    output: Path = typer.Option(..., help="Output shot-windows JSON path"),
    backend: str = typer.Option("slowfast", help="Shot classifier backend (see shot_classification.registry)"),
    tracking_strategy: str = typer.Option("raw", help="raw | bytetrack | offline_dp | windowed_dp"),
    fill: str = typer.Option("samurai", help="Gap filling: samurai | interp | none"),
    window_sec: float = typer.Option(5.0, help="Sliding window size in seconds"),
    stride_sec: float = typer.Option(2.0, help="Sliding window stride in seconds"),
    threshold: float = typer.Option(0.5, help="Shot-probability threshold"),
    max_frames: Optional[int] = typer.Option(None, help="Limit frames processed (for quick testing)"),
) -> None:
    """Detect the ball, track it, and classify sliding windows as shot / no-shot.

    Defaults are the measured ones: `slowfast` is the production backend (0.9265 vs
    resnet_lstm's 0.8917, paired 3/3 seeds) and 5.0 s is the trained window length --
    shortening it collapses shot recall (0.950 at 5.0 s, 0.683 at 3.5 s, 0.063 at 1.5 s)
    and AUC falls with it, so it is lost discrimination rather than a tunable tradeoff.
    slowfast needs PYTORCH_ENABLE_MPS_FALLBACK=1 on Apple Silicon.

    **This answers "is there a shot in this window", not "when".** On continuous footage
    it fires on ~93% of frames and is nearly useless as a gate; use `bed analyze`, which
    detects shots with the 1.5 s release model instead.

    Note: frames where the tracker only interpolated a position (no real detection)
    fall back to a zero embedding rather than a re-computed one, since frames aren't
    kept in memory after the detection pass. A future pass could re-crop from a
    second video read at interpolated positions for exact parity with the original
    prototype's single-pass design.
    """
    from bed.shot_classification.registry import get as get_shot_classifier

    clf = get_shot_classifier(backend)
    detector = BallDetector()

    detections_by_frame: List[List[Detection]] = []
    with VideoReader(video) as reader:
        fps = reader.fps
        for idx, frame in enumerate(reader.frames()):
            if max_frames is not None and idx >= max_frames:
                break
            candidates = detector.detect(frame, frame_idx=idx)
            if hasattr(clf, "embed"):
                for c in candidates:
                    c.embedding = clf.embed(frame, c).tolist()
            detections_by_frame.append(candidates)

    from bed.tracking.pipeline import resolve_ball_track

    resolved = resolve_ball_track(detections_by_frame, video_path=str(video),
                                  strategy=tracking_strategy, fill=fill)

    embeddings = [
        np.array(d.embedding, dtype=np.float32) if d is not None and d.embedding is not None else np.zeros(512, dtype=np.float32)
        for d in resolved
    ]

    results = clf.classify_from_embeddings(
        embeddings, fps=fps, window_sec=window_sec, stride_sec=stride_sec, threshold=threshold
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    typer.echo(f"Wrote {len(results)} window results to {output}")


@app.command("track-possession")
def track_possession(
    video: Path = typer.Option(..., exists=True, help="Input video path"),
    output: Path = typer.Option(..., help="Output possession-spans JSON path"),
    strategy: str = typer.Option(
        "bbox_state_machine", help="Possession strategy: bbox_state_machine | pose_based"
    ),
    tracking_strategy: str = typer.Option("raw", help="Ball tracking strategy used to resolve the ball"),
    fill: str = typer.Option("samurai", help="Gap filling: samurai | interp | none"),
    possession_window: float = typer.Option(0.2, help="Seconds of continuous containment to gain possession"),
    possession_lost_window: float = typer.Option(0.5, help="Seconds of the ball outside to lose possession"),
    max_gap: int = typer.Option(25, help="Longest run of missing ball frames to fill (0 disables filling)"),
    refine: Optional[str] = typer.Option(
        None, help="Refine possessor boxes with SAM masks: sam2_samurai (recommended) | sam1"
    ),
    max_frames: Optional[int] = typer.Option(None, help="Limit frames processed (for quick testing)"),
) -> None:
    """Detect ball + players, resolve the ball trajectory, and track who has possession.

    Ball continuity matters here: the state machine needs N *consecutive* frames of
    containment, so gaps are filled before possession logic runs.

    **Nothing here is measured.** There is no possession ground truth in this repo, so
    every result is "the code ran", never "it is right". Read CLAUDE.md's "Possession: the
    next subsystem" before trusting or extending this.

    Two things to know before changing `--fill`. Coverage is no longer the problem it was
    when this was written -- the shipped tracker resolves 90% of frames on a full game, not
    the ~20% recorded in Phase 3a. But gap-filling has a measured false-positive rate of
    1.000: it invents a ball in every genuinely-absent frame. That was harmless for shot
    classification and is NOT harmless here, because a fabricated position inside the wrong
    player's box yields a confident, wrong possessor. `--fill none` plus an explicit
    no-ball state is the more honest baseline until this is scored.
    """
    from bed.detection.player import PlayerDetector
    from bed.possession.factory import select_strategy as select_possession
    from bed.possession.spans import spans_from_possessors
    from bed.tracking.interpolation import interpolate_gaps

    ball_detector = BallDetector()
    player_detector = PlayerDetector()

    # pose_based needs per-frame keypoints; the bbox strategy doesn't, and posing
    # every player every frame is expensive, so only load the model when needed.
    pose_detector = None
    if strategy == "pose_based":
        from bed.detection.pose import PoseDetector

        pose_detector = PoseDetector()

    ball_by_frame: List[List[Detection]] = []
    players_by_frame: List[List[Detection]] = []
    pose_by_frame: List[list] = []
    with VideoReader(video) as reader:
        fps = reader.fps
        for idx, frame in enumerate(reader.frames()):
            if max_frames is not None and idx >= max_frames:
                break
            balls = ball_detector.detect(frame, frame_idx=idx)
            players = player_detector.detect_players(frame, frame_idx=idx)
            ball_by_frame.append(balls)
            players_by_frame.append(players)
            if pose_detector is not None:
                nearest_ball = max(balls, key=lambda d: d.conf) if balls else None
                pose_by_frame.append(
                    pose_detector.detect_for_players(frame, players, near=nearest_ball)
                )
            else:
                pose_by_frame.append([])

    from bed.tracking.pipeline import resolve_ball_track

    resolved_ball = resolve_ball_track(ball_by_frame, video_path=str(video),
                                       strategy=tracking_strategy, fill=fill, max_gap=max_gap)

    tracker = select_possession(
        strategy,
        fps=fps,
        possession_window=possession_window,
        possession_lost_window=possession_lost_window,
    )

    possessors = [
        tracker.update(ball, players, pose_results=poses)
        for ball, players, poses in zip(resolved_ball, players_by_frame, pose_by_frame)
    ]
    spans = spans_from_possessors(possessors)

    if refine and spans:
        from bed.possession.sam_refinement import refine_spans

        typer.echo(f"Refining {len(spans)} span(s) with '{refine}'...")
        refine_spans(str(video), spans, backend=refine)

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w") as f:
        json.dump([s.to_dict(fps=fps) for s in spans], f, indent=2)

    ball_frames = sum(1 for d in resolved_ball if d is not None)
    typer.echo(
        f"Ball resolved in {ball_frames}/{len(resolved_ball)} frames; "
        f"found {len(spans)} possession span(s) -> {output}"
    )


@app.command("train")
def train(
    arch: str = typer.Argument(..., help="trajectory-lstm | slowfast | timesformer"),
    data: Path = typer.Option(..., exists=True, help="Dataset root (.npz for trajectory-lstm, clip dir otherwise)"),
    output_dir: Path = typer.Option(..., help="Where to write best_model.pt and history.json"),
    epochs: int = typer.Option(30),
    batch_size: int = typer.Option(8),
    lr: float = typer.Option(1e-4),
    val_split: float = typer.Option(0.2),
    num_frames: int = typer.Option(32, help="Clip length for the video backends"),
    seed: int = typer.Option(42),
) -> None:
    """Train a shot-classification backend.

    Checkpoints are written in the same format `bed.shot_classification` loads, so a
    trained model can be pointed at from configs/models_registry.yaml directly.
    """
    import logging

    from bed.training.common import TrainingConfig

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    config = TrainingConfig(
        epochs=epochs, batch_size=batch_size, lr=lr, val_split=val_split, seed=seed
    )

    normalized = arch.replace("_", "-")
    if normalized == "trajectory-lstm":
        from bed.training.train_trajectory_lstm import train_trajectory_lstm

        result = train_trajectory_lstm(data, output_dir, config=config)
    elif normalized in ("slowfast", "timesformer"):
        from bed.training.train_video_clip import train_video_clip_model

        result = train_video_clip_model(normalized, data, output_dir, config=config, num_frames=num_frames)
    else:
        raise typer.BadParameter(
            f"Unknown architecture '{arch}'. Choices: trajectory-lstm | slowfast | timesformer. "
            "(resnet-lstm and vit-temporal train from crop caches; not yet wired to this command.)"
        )

    typer.echo(f"best val_acc {result['best_val_acc']:.4f} -> {result['output_dir']}")


@app.command("build-dataset")
def build_dataset(
    kind: str = typer.Argument(..., help="shot-embeddings | hoop-features"),
    clips_root: Path = typer.Option(..., exists=True, help="Root containing per-class clip subdirectories"),
    output: Path = typer.Option(..., help="Output path (.npz for hoop-features, dir for shot-embeddings)"),
    positive_dir: str = typer.Option("shot", help="Subdirectory holding positive-class clips"),
    negative_dir: str = typer.Option("no_shot", help="Subdirectory holding negative-class clips"),
    target_frames: int = typer.Option(150),
    limit: Optional[int] = typer.Option(None, help="Process at most N clips per class (for a quick trial run)"),
    frame_stride: int = typer.Option(2, help="Detect on every Nth frame"),
    tiled_ball_detection: bool = typer.Option(
        False, help="Tile frames for ball detection (~6x slower; only needed for full-resolution footage)"
    ),
) -> None:
    """Build a training dataset from raw clips.

    `hoop-features` runs ball + rim detection over every clip and writes the 5-D
    hoop-centric trajectory features the trajectory-LSTM trains on. This is the
    expensive step -- roughly 40ms/frame/detector on this machine, so a full run
    over the ~3400-clip shot/no_shot set is a multi-hour job. Use --limit first.
    """
    import logging

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    kind = kind.replace("_", "-")

    if kind == "shot-embeddings":
        from bed.data_prep.build_embeddings import build_embedding_cache

        stats = build_embedding_cache(
            clips_root=clips_root,
            cache_dir=output,
            class_dirs=[(negative_dir, 0), (positive_dir, 1)],
            target_frames=target_frames,
            frame_stride=frame_stride,
            limit=limit,
        )
        typer.echo(
            f"cached {stats['written']} clips "
            f"({stats['skipped']} already present, {stats['failed']} failed) -> {output}"
        )
        return

    if kind != "hoop-features":
        raise typer.BadParameter(
            f"Unknown dataset kind '{kind}'. Choices: shot-embeddings | hoop-features"
        )

    from bed.data_prep.build_hoop_features import build_hoop_feature_dataset

    stats = build_hoop_feature_dataset(
        clips_root=clips_root,
        output=output,
        class_dirs=[(negative_dir, 0), (positive_dir, 1)],
        target_frames=target_frames,
        limit=limit,
        frame_stride=frame_stride,
        tiled_ball_detection=tiled_ball_detection,
    )
    typer.echo(
        f"wrote {stats['written']} clips ({stats['skipped']} skipped) -> {output}"
    )


@app.command("prepare-clips")
def prepare_clips(
    stage: str = typer.Argument(..., help="detect | track | embed | all"),
    clips_root: Path = typer.Option(..., exists=True, help="Root with per-class clip subdirectories"),
    out_root: Path = typer.Option(Path("data/processed"), help="Where the stage caches live"),
    frame_stride: int = typer.Option(2, help="Detect/embed on every Nth frame"),
    conf: float = typer.Option(0.10, help="Detector confidence threshold"),
    strategy: Optional[str] = typer.Option(None, help="Tracking strategy (default: raw)"),
    fill: Optional[str] = typer.Option(None, help="Gap filling (default: samurai)"),
    max_gap: Optional[int] = typer.Option(None, help="Longest gap to fill (default: 25)"),
    limit: Optional[int] = typer.Option(None, help="Process at most N clips per class"),
) -> None:
    """Build the clip dataset in three independently-cached stages.

    detect -> raw YOLO candidates per frame   (~6.2h, the expensive one, run once)
    track  -> one ball position per frame     (~0.5h, reads stage 1, cheap to redo)
    embed  -> ResNet embeddings from crops    (~1.5h, uses stage 2's positions)

    Splitting them means changing the tracker or the crop no longer costs a full
    re-detection. Every stage skips clips it has already written, so runs resume.
    """
    import logging

    from bed.data_prep.clip_stages import detect_clips, embed_clips, track_clips

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    detections, tracks, embeddings = (out_root / "detections", out_root / "tracks",
                                      out_root / "embeddings")
    stage = stage.lower()
    if stage not in ("detect", "track", "embed", "all"):
        raise typer.BadParameter("stage must be detect | track | embed | all")

    if stage in ("detect", "all"):
        s = detect_clips(clips_root, detections, frame_stride=frame_stride, conf=conf, limit=limit)
        typer.echo(f"detect: {s['written']} written, {s['skipped']} cached, {s['failed']} failed -> {detections}")
    if stage in ("track", "all"):
        s = track_clips(detections, clips_root, tracks, strategy=strategy, fill=fill,
                        max_gap=max_gap, limit=limit)
        typer.echo(f"track: {s['written']} written, {s['skipped']} cached, {s['failed']} failed -> {tracks}")
    if stage in ("embed", "all"):
        s = embed_clips(tracks, clips_root, embeddings, limit=limit)
        typer.echo(f"embed: {s['written']} written, {s['skipped']} cached, {s['failed']} failed -> {embeddings}")


@app.command("tune")
def tune(
    cache_dir: Path = typer.Option(..., exists=True, help="Cached embeddings directory"),
    output_dir: Path = typer.Option(..., help="Where to write trial results"),
    trials: int = typer.Option(30, help="Number of random-search trials"),
    epochs: int = typer.Option(30, help="Epochs per trial"),
    val_split: float = typer.Option(0.2),
    group_max_gap: int = typer.Option(5, help="Clip-ID gap that separates two plays"),
    seed: int = typer.Option(42),
) -> None:
    """Random-search hyperparameters for the ResNet-LSTM shot classifier.

    Requires an embedding cache from `bed build-dataset shot-embeddings`; every trial
    trains the LSTM head only, so a trial takes seconds rather than hours.
    """
    import logging

    from bed.training.common import TrainingConfig
    from bed.training.hpo import random_search, summarize
    from bed.training.train_resnet_lstm import train_resnet_lstm

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    def run_trial(trial_dir, hidden_dim, num_layers, dropout, pooling, lr, weight_decay, batch_size, label_smoothing):
        return train_resnet_lstm(
            cache_dir,
            trial_dir,
            config=TrainingConfig(
                epochs=epochs, batch_size=batch_size, lr=lr, weight_decay=weight_decay,
                label_smoothing=label_smoothing, val_split=val_split, seed=seed,
                early_stopping_patience=8,
            ),
            hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout, pooling=pooling,
            group_max_gap=group_max_gap, verbose=False,
        )

    results = random_search(run_trial, num_trials=trials, seed=seed, output_dir=output_dir)
    typer.echo("\n" + summarize(results))
    best = results[0]
    typer.echo(f"\nbest val_acc {best['best_val_acc']:.4f} -> {output_dir}/results.json")


@app.command("calibrate")
def calibrate(
    video: Path = typer.Option(..., exists=True, help="Input video path"),
    output: Path = typer.Option(..., help="Output homography matrix (.txt)"),
    frame: int = typer.Option(0, help="Frame index to calibrate on"),
    overlay: Optional[Path] = typer.Option(None, help="Also write a court-overlay image here"),
    min_confidence: float = typer.Option(0.5, help="Minimum keypoint heatmap confidence"),
    ransac_threshold: float = typer.Option(20.0, help="RANSAC inlier threshold in pixels"),
) -> None:
    """Estimate the court-to-image homography for a frame using KaliCalib.

    Standalone by design -- calibration is not a stage of the video pipeline, it
    produces an artifact other tools may consume.
    """
    import logging

    import cv2
    import numpy as np

    from bed.calibration.calibrator import KaliCalibCalibrator
    from bed.calibration.court import COURT_LENGTH_CM, COURT_WIDTH_CM

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    with VideoReader(video) as reader:
        image = None
        for idx, current in enumerate(reader.frames()):
            if idx == frame:
                image = current
                break
    if image is None:
        raise typer.BadParameter(f"video has no frame {frame}")

    homography = KaliCalibCalibrator(
        min_keypoint_confidence=min_confidence, ransac_threshold_px=ransac_threshold
    ).calibrate(image)

    if homography is None:
        typer.echo("Calibration failed: the court could not be located confidently in this frame.")
        raise typer.Exit(code=1)

    homography.save(output)
    typer.echo(
        f"homography fitted from {homography.num_inliers}/{homography.num_points_used} keypoints "
        f"({homography.inlier_ratio:.0%} inliers, {homography.reprojection_error_px:.1f}px mean error) -> {output}"
    )

    if overlay is not None:
        vis = image.copy()
        corners = [[0, 0], [COURT_LENGTH_CM, 0], [COURT_LENGTH_CM, COURT_WIDTH_CM], [0, COURT_WIDTH_CM], [0, 0]]
        for start, end in zip(corners, corners[1:]):
            projected = homography.court_to_image(np.array([start, end]))
            if np.isfinite(projected).all():
                cv2.line(vis, tuple(np.int32(projected[0])), tuple(np.int32(projected[1])), (0, 255, 0), 3)
        overlay.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(overlay), vis)
        typer.echo(f"overlay -> {overlay}")


@app.command("analyze")
def analyze(
    video: Path = typer.Option(..., exists=True, help="Input video path"),
    output: Path = typer.Option(Path("outputs/analysis.json"), help="Output JSON path"),
    render: Optional[Path] = typer.Option(None, help="Also render an annotated video here"),
    start: int = typer.Option(0, help="First frame to analyze"),
    end: Optional[int] = typer.Option(None, help="Stop before this frame (all frames if unset)"),
    detector: str = typer.Option("release", help="Shot detector: release | kinematic"),
    placement: str = typer.Option("middle", help="Release placement within a run: middle | "
                                                 "halfmax | centroid | edge | start | peak. "
                                                 "'middle' ships by choice; 'halfmax' is more "
                                                 "accurate (0.76 vs 0.52 within +/-5 frames)."),
    threshold: float = typer.Option(0.5, help="P(release) threshold"),
    min_consecutive: int = typer.Option(5, help="Windows that must be consecutively above threshold"),
    conf: float = typer.Option(0.1, help="Ball detector confidence"),
    no_outcome: bool = typer.Option(False, "--no-outcome", help="Skip made/missed classification"),
    refresh: bool = typer.Option(False, help="Recompute cached stages instead of reusing them"),
    cache_dir: Path = typer.Option(Path("outputs/cache"), help="Where per-video stage caches live"),
    chunk_frames: int = typer.Option(2500, help="Frames held in RAM at once. A full game "
                                                "cannot be loaded whole (16685 frames at "
                                                "1080p is 104 GB), so long videos are "
                                                "processed in overlapping chunks."),
) -> None:
    """Detect ball, rim and scene cuts, then find every shot and call it made or missed.

    The whole pipeline in one command. Intermediate stages are cached under
    `--cache-dir` keyed by video and frame range, so re-running with different event
    thresholds costs only the model passes, not detection.

    Needs PYTORCH_ENABLE_MPS_FALLBACK=1 on Apple Silicon (SlowFast's 3D max-pool has no
    MPS kernel).

    Long videos are split into chunks of `--chunk-frames`, each loaded with 8 s of extra
    context on both sides but owning only its core range, so every event is reported once
    and always by a chunk that had full context around it. Rendering is only supported for
    single-chunk runs, since the renderer needs every frame in memory.

    `--detector kinematic` selects the older route that finds shots from ball kinematics
    plus rim arrivals instead of the release model. It is less accurate at timing but has
    no dependency on the release checkpoint; see scripts/locate_shots.py.
    """
    import time

    from bed.pipeline import events as ev
    from bed.pipeline import stages

    if detector != "release":
        raise typer.BadParameter(
            "Only --detector release is wired into `bed analyze`. The kinematic route "
            "still lives in scripts/locate_shots.py; run it directly.")

    total_frames, probe_fps, width, height = stages.video_info(video)
    stop = total_frames if end is None else min(end, total_frames)
    overlap = int(stages.CHUNK_OVERLAP_SEC * probe_fps)
    chunks = stages.plan_chunks(start, stop, chunk_frames, overlap)
    per_chunk_gb = chunk_frames * width * height * 3 / 1e9
    typer.echo(f"{video}: {total_frames} frames, {width}x{height} @ {probe_fps:.2f} fps")
    typer.echo(f"analyzing [{start}, {stop}) in {len(chunks)} chunk(s) of <= {chunk_frames} "
               f"frames (~{per_chunk_gb:.1f} GB each, {overlap} frames overlap)")
    if render and len(chunks) > 1:
        raise typer.BadParameter(
            f"--render needs all frames in memory but this run is {len(chunks)} chunks. "
            f"Render a sub-range instead, e.g. --start/--end within {chunk_frames} frames.")

    started = time.time()
    all_events, all_curve, all_cuts = [], [], []
    detector_model = outcome_model = None
    resolved_total = frames_total = 0

    for index, (load_start, load_end, core_start, core_end) in enumerate(chunks, 1):
        chunk_started = time.time()
        typer.echo(f"\n[chunk {index}/{len(chunks)}] frames {load_start}-{load_end} "
                   f"(owns {core_start}-{core_end})")
        ctx = stages.load_frames(video, start=load_start, end=load_end,
                                 cache_root=cache_dir, conf=conf)
        offset = load_start   # ctx frame indices are chunk-relative

        track = stages.ball_by_frame(ctx, conf=conf, refresh=refresh)
        resolved = sum(1 for d in track if d is not None)
        resolved_total += resolved
        frames_total += len(ctx)
        cuts = [c + offset for c in stages.scene_cuts(ctx, refresh=refresh)]
        all_cuts.extend(cuts)
        typer.echo(f"  ball {resolved}/{len(ctx)} ({resolved / max(1, len(ctx)):.0%})   "
                   f"cuts {cuts}")

        if detector_model is None:
            detector_model = ev.ReleaseDetector()
        releases, plan, probs = ev.detect_releases(
            ctx, threshold=threshold, min_consecutive=min_consecutive,
            placement=placement, detector=detector_model, refresh=refresh)
        all_curve.extend({"frame": int(c) + offset, "prob": round(float(p), 4)}
                         for (c, _a), p in zip(plan, probs))

        # own only the core range, so overlap regions are not double-reported
        owned = [r for r in releases if core_start <= r.frame + offset < core_end]
        typer.echo(f"  {len(owned)} release(s) owned "
                   f"{[r.frame + offset for r in owned]}"
                   + (f"  ({len(releases) - len(owned)} in overlap, left to a neighbour)"
                      if len(releases) != len(owned) else ""))

        chunk_events = [ev.ShotEvent(release=r) for r in owned]
        if not no_outcome and owned:
            if outcome_model is None:
                from bed.shot_classification.outcome import ShotOutcomeClassifier

                outcome_model = ShotOutcomeClassifier()
            chunk_events = ev.classify_outcomes(ctx, owned, classifier=outcome_model,
                                                refresh=refresh)

        for event in chunk_events:
            event.release.frame += offset
            event.release.time = event.release.frame / ctx.fps
            event.release.run = [event.release.run[0] + offset, event.release.run[1] + offset]
            if event.outcome is not None:
                event.outcome.resolution_frame += offset
                event.outcome.resolution_time = event.outcome.resolution_frame / ctx.fps
                event.outcome.curve_frames = [f + offset for f in event.outcome.curve_frames]
                flight = event.outcome.resolution_time - event.release.time
                typer.echo(f"    {event.release.frame:>6}  "
                           f"{'MADE' if event.outcome.made else 'MISSED':<7}"
                           f"p={event.outcome.probability:.3f}  flight {flight:.2f}s  "
                           f"edge {event.outcome.edge_strength:.2f}"
                           + ("" if event.outcome.timing_reliable else "  [contaminated]"))
        all_events.extend(chunk_events)
        fps_rate = len(ctx) / max(1e-9, time.time() - chunk_started)
        typer.echo(f"  chunk done in {time.time() - chunk_started:.1f}s "
                   f"({fps_rate:.1f} frames/s)")
        del ctx, track

    elapsed = time.time() - started
    all_events.sort(key=lambda e: e.release.frame)
    scored = [e for e in all_events if e.outcome is not None]
    made = sum(1 for e in scored if e.outcome.made)
    typer.echo(f"\n{'=' * 60}")
    typer.echo(f"{len(all_events)} shots   {made} made / {len(scored) - made} missed")
    typer.echo(f"ball resolved in {resolved_total}/{frames_total} chunk-frames")
    video_minutes = (stop - start) / probe_fps / 60
    typer.echo(f"total {elapsed / 60:.1f} min for {stop - start} frames "
               f"({(stop - start) / max(1e-9, elapsed):.1f} output frames/s; "
               f"{frames_total / max(1e-9, elapsed):.1f} incl. chunk overlap)")
    typer.echo(f"{elapsed / 60 / max(1e-9, video_minutes):.1f} min of compute per minute "
               f"of video ({video_minutes:.1f} min of footage)")

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "video": str(video), "frames": stop - start, "fps": probe_fps,
        "start": start, "end": stop, "detector": detector, "placement": placement,
        "threshold": threshold, "min_consecutive": min_consecutive,
        "chunks": len(chunks), "seconds": round(elapsed, 1),
        "scene_cuts": sorted(set(all_cuts)),
        "curve": all_curve,
        "shots": [e.to_dict() for e in all_events],
    }, indent=1))
    typer.echo(f"wrote {output}")

    if render:
        from bed.pipeline.render import render_analysis

        ctx = stages.load_frames(video, start=start, end=stop, cache_root=cache_dir, conf=conf)
        plan = [(c["frame"], 0) for c in all_curve]
        probs = np.array([c["prob"] for c in all_curve])
        render_analysis(render, ctx, stages.ball_by_frame(ctx, conf=conf), all_events,
                        sorted(set(all_cuts)), plan, probs, threshold)
        typer.echo(f"wrote {render}")


@app.command("render")
def render_cmd(
    analysis: Path = typer.Option(..., exists=True, help="JSON written by `bed analyze`"),
    output: Path = typer.Option(..., help="Output annotated video path"),
    video: Optional[Path] = typer.Option(None, help="Source video (defaults to the one named in the analysis)"),
    conf: float = typer.Option(0.1, help="Ball confidence, to locate the stage caches"),
    chunk_frames: int = typer.Option(2500, help="Must match the analyze run, to locate its caches"),
    cache_dir: Path = typer.Option(Path("outputs/cache"), help="Where per-video stage caches live"),
    no_ball: bool = typer.Option(False, "--no-ball", help="Skip the ball overlay"),
) -> None:
    """Render an annotated video from a finished `bed analyze` run.

    Separate from `analyze` because analysis is expensive (a full game is ~56 min) and
    rendering is not -- you should never have to re-run detection to change the video.
    Streams frames, so it works on a full game where `analyze --render` cannot.

    The ball overlay is reassembled from the per-chunk stage caches, which is why this
    needs `--chunk-frames`/`--conf` to match the analyze run. Pass `--no-ball` if the
    caches are gone.
    """
    from bed.common.detections import read_jsonl
    from bed.pipeline import stages
    from bed.pipeline.render import render_streaming
    from bed.shot_classification.outcome import ShotOutcome
    from bed.pipeline.events import Release, ShotEvent

    payload = json.loads(analysis.read_text())
    source = video or Path(payload["video"])
    start, stop = payload.get("start", 0), payload["end"]
    total, fps = payload["frames"], payload["fps"]

    events = []
    for shot in payload["shots"]:
        release = Release(**shot["release"])
        release.frame -= start
        outcome = None
        if "outcome" in shot:
            outcome = ShotOutcome(**shot["outcome"])
            outcome.resolution_frame -= start
        events.append(ShotEvent(release=release, outcome=outcome))

    samples = sorted((c["frame"] - start, c["prob"]) for c in payload["curve"])
    cuts = [c - start for c in payload["scene_cuts"]]

    ball = [None] * total
    if not no_ball:
        overlap = int(stages.CHUNK_OVERLAP_SEC * fps)
        found = 0
        for load_start, load_end, core_start, core_end in stages.plan_chunks(
                start, stop, chunk_frames, overlap):
            path = cache_dir / stages.cache_key(source, load_start, load_end, conf) / "ball_track.jsonl"
            if not path.exists():
                continue
            for det in read_jsonl(path):
                absolute = det.frame + load_start
                if core_start <= absolute < core_end and 0 <= absolute - start < total:
                    ball[absolute - start] = det
                    found += 1
        typer.echo(f"ball overlay from stage caches: {found}/{total} frames")

    typer.echo(f"rendering {total} frames of {source} ...")
    render_streaming(output, source, total, fps, ball, events, cuts, samples,
                     payload.get("threshold", 0.5), start=start)
    made = sum(1 for e in events if e.outcome is not None and e.outcome.made)
    typer.echo(f"wrote {output}  ({len(events)} shots, {made} made / "
               f"{len(events) - made} missed)")


if __name__ == "__main__":
    app()
