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
    strategy: str = typer.Option("offline_dp", help="bytetrack | offline_dp | windowed_dp"),
) -> None:
    """Resolve a single ball trajectory per frame from candidate detections."""
    raw = load_detections(detections)
    if not raw:
        typer.echo("No detections found in input.")
        raise typer.Exit(code=1)

    max_frame = max(d.frame for d in raw)
    by_frame: List[List[Detection]] = [[] for _ in range(max_frame + 1)]
    for d in raw:
        by_frame[d.frame].append(d)

    tracker = select_strategy(strategy)
    resolved = tracker.track(by_frame)
    resolved_detections = [d for d in resolved if d is not None]
    write_jsonl(resolved_detections, output)
    typer.echo(f"Resolved {len(resolved_detections)}/{len(by_frame)} frames using '{strategy}' -> {output}")


@app.command("classify-shots")
def classify_shots(
    video: Path = typer.Option(..., exists=True, help="Input video path"),
    output: Path = typer.Option(..., help="Output shot-windows JSON path"),
    backend: str = typer.Option("resnet_lstm", help="Shot classifier backend (see shot_classification.registry)"),
    tracking_strategy: str = typer.Option("windowed_dp", help="bytetrack | offline_dp | windowed_dp"),
    window_sec: float = typer.Option(6.0, help="Sliding window size in seconds"),
    stride_sec: float = typer.Option(2.0, help="Sliding window stride in seconds"),
    threshold: float = typer.Option(0.5, help="Shot-probability threshold"),
    max_frames: Optional[int] = typer.Option(None, help="Limit frames processed (for quick testing)"),
) -> None:
    """Detect the ball, track it, and classify sliding windows as shot / no-shot.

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

    tracker = select_strategy(tracking_strategy)
    resolved = tracker.track(detections_by_frame)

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


if __name__ == "__main__":
    app()
