"""`bed` CLI entrypoint."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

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


if __name__ == "__main__":
    app()
